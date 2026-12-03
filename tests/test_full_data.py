import json
from dataclasses import replace

import pytest
from PIL import Image

from src.cub_pipeline import train as runner
from src.cub_pipeline.checkpoint import load_run_checkpoint, save_checkpoint
from src.cub_pipeline.config import load_config
from src.cub_pipeline.data import build_split, dataset_fingerprint, split_fingerprint
from src.cub_pipeline.evaluate import evaluate


@pytest.fixture
def reviewed(tmp_path):
    root = tmp_path / "images"
    for label in range(2):
        folder = root / f"species-{label}"
        folder.mkdir(parents=True)
        for index in range(4):
            Image.new("L", (20, 20), 20 + label * 100 + index * 12).save(
                folder / f"{index}.jpg"
            )
    config = replace(
        load_config("configs/baseline.yaml"),
        train_dir=str(root),
        output_dir=str(tmp_path / "runs"),
        num_classes=2,
        epochs=1,
        cpu_threads=1,
        batch_size=2,
        image_size=16,
    )
    _, _, manifest = build_split(config)
    # Exercise explicit ordering that differs from the generated split.
    for name in ("train", "internal_val"):
        manifest[name].reverse()
    path = tmp_path / "reviewed.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    config = replace(
        config,
        split_manifest=str(path),
        split_sha256=split_fingerprint(manifest),
        dataset_sha256="0" * 64,
    )
    train, val, _ = build_split(config)
    return replace(config, dataset_sha256=dataset_fingerprint(train, val)), manifest


@pytest.mark.parametrize(
    "fault", ["path", "type", "duplicate", "coverage", "mapping", "pin"]
)
def test_invalid_reviewed_manifest(reviewed, fault):
    from pathlib import Path

    config, manifest = reviewed
    row = manifest["train"][0]
    if fault == "path":
        row["path"] = "../" + row["path"]
    elif fault == "type":
        row["label"] = bool(row["label"])
    elif fault == "duplicate":
        manifest["train"].append(manifest["internal_val"][0])
    elif fault == "coverage":
        manifest["train"] = [r for r in manifest["train"] if r["label"] == 0]
    else:
        manifest["class_to_label"]["species-0"] = False
    Path(config.split_manifest).write_text(json.dumps(manifest), encoding="utf-8")
    if fault != "pin":
        config = replace(config, split_sha256=split_fingerprint(manifest))
    with pytest.raises(ValueError, match="[Rr]eviewed"):
        build_split(config)


@pytest.mark.parametrize("interrupted_view", ["best.pth", "history.json"])
def test_recover_reviewed_commit(reviewed, monkeypatch, interrupted_view):
    config, manifest = reviewed
    save = runner.save_checkpoint
    write = runner.write_json

    def interrupt(delegate):
        def wrapped(path, value):
            if path.name == interrupted_view:
                raise OSError("simulated interruption")
            return delegate(path, value)

        return wrapped

    with monkeypatch.context() as patch:
        patch.setattr(runner, "save_checkpoint", interrupt(save))
        patch.setattr(runner, "write_json", interrupt(write))
        with pytest.raises(OSError, match="simulated interruption"):
            runner.train(config)

    from pathlib import Path

    [source] = list(Path(config.output_dir).glob("*/latest.pth"))
    before = source.read_bytes()
    committed = load_run_checkpoint(source)
    assert committed["epoch"] == 1 and committed["manifest"] == manifest
    with monkeypatch.context() as patch:

        def unexpected_epoch(*args, **kwargs):
            pytest.fail("Recovery ran a training or validation epoch")

        patch.setattr(runner, "run_epoch", unexpected_epoch)
        recovered = runner.train(config, source, recover=True)
    assert source.read_bytes() == before
    assert evaluate(recovered).is_dir()
    resumed = runner.train(replace(config, epochs=2), source)
    assert load_run_checkpoint(resumed / "latest.pth")["epoch"] == 2
    _, val, _ = build_split(config)
    Image.new("L", (20, 20), 255).save(val[0][0])
    with pytest.raises(ValueError, match="image contents"):
        runner.train(replace(config, epochs=2), source)
    with pytest.raises(ValueError, match="image contents"):
        evaluate(recovered)


def test_reject_incomplete_run_checkpoint(tmp_path):
    path = tmp_path / "latest.pth"
    save_checkpoint(path, {"format_version": 1, "epoch": 1})
    with pytest.raises(ValueError, match="Incomplete pipeline checkpoint"):
        load_run_checkpoint(path)
    original = path.read_bytes()
    path.write_bytes(original[: len(original) // 2])
    with pytest.raises(ValueError, match="Unreadable pipeline checkpoint"):
        load_run_checkpoint(path)

import json
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.cnn_model import BirdCNN
from src.cub_pipeline.checkpoint import load_checkpoint, save_checkpoint
from src.cub_pipeline.compare import comparison_rows
from src.cub_pipeline.config import load_config
from src.cub_pipeline.data import build_split, make_loader
from src.cub_pipeline.evaluate import evaluate
from src.cub_pipeline.profiling import benchmark
from src.cub_pipeline.reproducibility import seed_everything
from src.cub_pipeline.train import make_optimizer, train
from src.task1_svm import calculate_metrics


@pytest.fixture
def config(tmp_path):
    for label in range(2):
        folder = tmp_path / "train" / f"bird-{label}"
        folder.mkdir(parents=True)
        for index in range(4):
            Image.new("L", (21, 19), 30 + index * 20 + label * 100).save(
                folder / f"{index}.jpg"
            )
    return replace(
        load_config("configs/baseline.yaml"),
        train_dir=str(tmp_path / "train"),
        output_dir=str(tmp_path / "runs"),
        num_classes=2,
        epochs=2,
        image_size=16,
        batch_size=2,
        cpu_threads=1,
        scheduler_patience=0,
        scheduler_factor=0.5,
    )


def test_split_transform_and_seeding(config):
    train_samples, val_samples, manifest = build_split(config)
    assert len(train_samples) == 6 and len(val_samples) == 2
    assert not {path for path, _ in train_samples} & {path for path, _ in val_samples}
    assert manifest == build_split(config)[2]
    seed_everything(config)
    values = random.random(), np.random.rand(), torch.rand(1).item()
    seed_everything(config)
    assert values == (random.random(), np.random.rand(), torch.rand(1).item())
    images, labels = next(iter(make_loader(val_samples, config, torch.Generator())))
    assert images.shape == (2, 3, 16, 16) and images.dtype == torch.float32
    assert torch.equal(images[:, 0], images[:, 1])
    assert torch.isfinite(images).all() and images.abs().max() <= 1
    assert labels.tolist() == [0, 1]
    with pytest.raises(ValueError, match="holdout"):
        build_split(replace(config, train_dir="data/val"))


@pytest.mark.parametrize("name", ["sgd", "momentum", "adam", "adamw"])
def test_optimizer_update(config, name):
    options = load_config(f"configs/optimizer_{name}.yaml")
    config = replace(
        config,
        optimizer=options.optimizer,
        momentum=options.momentum,
        learning_rate=options.learning_rate,
        weight_decay=options.weight_decay,
    )
    seed_everything(config)
    model = BirdCNN()
    assert sum(parameter.numel() for parameter in model.parameters()) == 353640
    optimizer = make_optimizer(model, config)
    before = model.classifier.weight.detach().clone()
    logits = model(torch.randn(2, 3, 16, 16))
    assert logits.shape == (2, 200)
    torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1])).backward()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )
    optimizer.step()
    assert not torch.equal(before, model.classifier.weight)


@pytest.mark.parametrize(
    "override",
    [
        "batch_size: 0",
        "image_size: 8",
        "augment: 'false'",
        "seed: -1",
        "learning_rate: .nan",
        "momentum: 0.9",
        "unknown_key: true",
        "name: '../unsafe'",
    ],
)
def test_config_validation(tmp_path, override):
    path = tmp_path / "config.yaml"
    path.write_text(override, encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(path)


def assert_state_equal(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_state_equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert type(left) is type(right) and len(left) == len(right)
        for item, expected in zip(left, right, strict=True):
            assert_state_equal(item, expected)
    else:
        assert left == right


@pytest.mark.parametrize("workers", [0, 1])
def test_checkpoint_resume(config, workers, monkeypatch):
    from src.cub_pipeline import train as training_module

    run_epoch = training_module.run_epoch

    def flat_validation(model, loader, criterion, device, optimizer=None):
        stats = run_epoch(model, loader, criterion, device, optimizer)
        if optimizer is None:
            stats.update(loss=1.0, accuracy=0.5)
        return stats

    monkeypatch.setattr(training_module, "run_epoch", flat_validation)
    config = replace(config, num_workers=workers, epochs=3)
    first = train(replace(config, epochs=2))
    previous = first / "latest.pth"
    original = previous.read_bytes()
    assert load_checkpoint(previous)["optimizer_state_dict"]["param_groups"][0][
        "lr"
    ] == (config.learning_rate * config.scheduler_factor)
    full_run = train(config)
    resumed_run = train(config, previous)
    assert previous.read_bytes() == original
    full = load_checkpoint(full_run / "latest.pth")
    resumed = load_checkpoint(resumed_run / "latest.pth")
    for key in (
        "epoch",
        "model_state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "rng",
        "manifest",
        "dataset_sha256",
        "best",
    ):
        assert_state_equal(full[key], resumed[key])
    assert_state_equal(
        [{k: v for k, v in row.items() if k != "seconds"} for row in full["history"]],
        [
            {k: v for k, v in row.items() if k != "seconds"}
            for row in resumed["history"]
        ],
    )
    best = load_checkpoint(resumed_run / "best.pth")
    assert best["epoch"] == resumed["best_epoch"] == 1
    assert load_config(resumed_run / "config.yaml") == config
    with pytest.raises(ValueError, match="original settings"):
        train(replace(config, learning_rate=0.01), previous)


def test_changed_image_and_duplicate_are_rejected(config):
    output = train(replace(config, epochs=1))
    training, validation, _ = build_split(config)
    path = validation[0][0]
    Image.new("L", (21, 19), 255).save(path)
    with pytest.raises(ValueError, match="unchanged.*image contents"):
        train(config, output / "latest.pth")
    with pytest.raises(ValueError, match="image contents differ"):
        evaluate(output)
    path.write_bytes(training[0][0].read_bytes())
    with pytest.raises(ValueError, match="share image bytes"):
        train(config)


def test_comparison_checks_manifest_and_runtime(config):
    output = train(replace(config, epochs=1))
    other = train(replace(config, epochs=1, name="second"))
    assert len(comparison_rows([output, other])) == 2
    metadata_path = other / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["environment"]["versions"]["torch"] = "different"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="runtime differ"):
        comparison_rows([output, other])
    manifest_path = other / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["train"].reverse()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest and metadata"):
        comparison_rows([other])


def test_results_metadata_and_evaluation(config):
    path = train(config)
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["run_id"] == path.name
    assert len(metadata["split_sha256"]) == 64
    assert metadata["environment"]["versions"]["torch"] == str(torch.__version__)
    assert len(comparison_rows([path])) == 2
    result = evaluate(path)
    scores = json.loads((result / "metrics.json").read_text(encoding="utf-8"))
    assert scores["samples"] == 2 and scores["split"] == "internal"
    assert sum(map(sum, scores["confusion_matrix"])) == 2
    for name in (
        "learning_curves.png",
        "confusion_matrix.png",
        "inference_example.json",
    ):
        assert (result / name).stat().st_size > 0
    with pytest.raises(ValueError, match="full-data run"):
        evaluate(path, official=True, confirm_final=True)
    best_path = path / "best.pth"
    best = load_checkpoint(best_path)
    best["model_state_dict"]["classifier.bias"] += 1
    save_checkpoint(best_path, best)
    with pytest.raises(
        ValueError, match="Selected checkpoint and latest state disagree"
    ):
        evaluate(path)


def test_known_macro_metrics():
    scores = calculate_metrics(np.array([0, 0, 1]), np.array([0, 0, 0]), ["a", "b"])
    assert scores["accuracy"] == pytest.approx(2 / 3)
    assert scores["macro_avg"] == pytest.approx(
        {"precision": 1 / 3, "recall": 0.5, "f1": 0.4}
    )
    assert scores["confusion_matrix"] == [[2, 0], [1, 0]]


def test_profiling(config):
    path = benchmark(config, measured_steps=3)
    result = json.loads((path / "benchmark.json").read_text(encoding="utf-8"))
    assert result["samples"] == 6 and result["observed_train_epoch_seconds"] > 0
    assert result["samples_per_second"] > 0 and (path / "trace.json").stat().st_size > 0


def test_mlflow(config, tmp_path):
    from mlflow.tracking import MlflowClient

    from src.cub_pipeline.tracking import log_run

    output = train(config)
    run_id = log_run(output, tmp_path / "tracking")
    assert log_run(output, tmp_path / "tracking") == run_id
    metadata = json.loads((output / "mlflow.json").read_text(encoding="utf-8"))
    client = MlflowClient(tracking_uri=metadata["tracking_uri"])
    run = client.get_run(run_id)
    assert run.info.status == "FINISHED" and run.data.params["optimizer"] == "adamw"
    assert run.info.run_id == run_id
    assert client.get_experiment(run.info.experiment_id).name == "CUB-200 BirdCNN"
    assert {
        "architecture",
        "learning_rate",
        "batch_size",
        "epochs",
        "weight_decay",
        "seed",
        "train_samples",
        "internal_val_samples",
        "split_sha256",
        "dataset_sha256",
    } <= run.data.params.keys()
    for metric in (
        "train_loss",
        "train_accuracy",
        "internal_val_loss",
        "internal_val_accuracy",
        "epoch_seconds",
        "learning_rate",
        "next_learning_rate",
        "generalization_gap",
    ):
        assert [value.step for value in client.get_metric_history(run_id, metric)] == [
            1,
            2,
        ]
    assert run.data.metrics["total_seconds"] > 0
    assert run.data.metrics["best_epoch"] in (1, 2)
    assert {Path(item.path).name for item in client.list_artifacts(run_id)} == {
        "config.yaml",
        "metadata.json",
        "history.json",
        "split_manifest.json",
        "best.pth",
    }


@pytest.mark.parametrize("phase", ["serialization", "replacement"])
def test_interrupted_checkpoint_write(tmp_path, monkeypatch, phase):
    from src.cub_pipeline import checkpoint

    path = tmp_path / "latest.pth"
    save_checkpoint(path, {"format_version": 1, "epoch": 1})
    original = path.read_bytes()

    def interrupt_save(state, stream):
        stream.write(b"partial checkpoint")
        stream.flush()
        raise KeyboardInterrupt

    def interrupt_replace(source, destination):
        assert source.stat().st_size > 0
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        if phase == "serialization":
            patch.setattr(checkpoint.torch, "save", interrupt_save)
        else:
            patch.setattr(checkpoint.os, "replace", interrupt_replace)
        with pytest.raises(KeyboardInterrupt):
            save_checkpoint(path, {"format_version": 1, "epoch": 2})
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]
    assert load_checkpoint(path)["epoch"] == 1
    save_checkpoint(path, {"format_version": 1, "epoch": 2})
    assert load_checkpoint(path)["epoch"] == 2


@pytest.mark.parametrize("payload", [b"", b"arbitrary corrupt bytes", b"PK\x03\x04"])
def test_corrupted_checkpoint(tmp_path, payload):
    path = tmp_path / "corrupted.pth"
    path.write_bytes(payload)
    with pytest.raises(ValueError, match="Unreadable pipeline checkpoint"):
        load_checkpoint(path)
    assert path.read_bytes() == payload


@pytest.mark.parametrize("scheduler", ["plateau", "none"])
def test_sgd_momentum_resume(config, scheduler):
    config = replace(config, optimizer="sgd", momentum=0.9, scheduler=scheduler)
    first = train(replace(config, epochs=1)) / "latest.pth"
    original = first.read_bytes()
    first_state = load_checkpoint(first)
    assert first_state["optimizer_state_dict"]["state"]
    assert all(
        torch.count_nonzero(state["momentum_buffer"]) > 0
        for state in first_state["optimizer_state_dict"]["state"].values()
    )
    expected = load_checkpoint(train(config) / "latest.pth")
    actual = load_checkpoint(train(config, first) / "latest.pth")
    for key in (
        "epoch",
        "model_state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "rng",
        "best",
    ):
        assert_state_equal(actual[key], expected[key])
    assert (actual["scheduler_state_dict"] is None) == (scheduler == "none")
    assert first.read_bytes() == original

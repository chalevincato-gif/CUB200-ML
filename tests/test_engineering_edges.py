import json
from dataclasses import replace

import numpy as np
import pytest
import torch
from PIL import Image

from src.cub_pipeline.audit_data import audit
from src.cub_pipeline.checkpoint import load_checkpoint, save_checkpoint
from src.cub_pipeline.config import load_config
from src.cub_pipeline.data import build_split, split_fingerprint
from src.cub_pipeline.train import make_optimizer


def test_audit_separates_exact_and_perceptual_matches(tmp_path):
    root = tmp_path / "training"
    rng = np.random.default_rng(7)
    for label in range(2):
        folder = root / f"species-{label}"
        folder.mkdir(parents=True)
        for index in range(2):
            pixels = rng.integers(0, 256, (64, 64), dtype=np.uint8)
            Image.fromarray(pixels).save(folder / f"{index}.jpg")
    config = replace(
        load_config("configs/baseline.yaml"), train_dir=str(root), num_classes=2
    )
    training, validation, manifest = build_split(config)
    validation[0][0].write_bytes(training[0][0].read_bytes())
    with Image.open(training[1][0]) as source:
        source.save(validation[1][0], comment=b"synthetic near-duplicate")
    assert validation[1][0].read_bytes() != training[1][0].read_bytes()
    original_bytes = {path: path.read_bytes() for path, _ in training + validation}

    output = tmp_path / "audit"
    audit(config, output)
    report = json.loads((output / "integrity.json").read_text(encoding="utf-8"))
    assert report["split_sha256"] == split_fingerprint(manifest)
    assert report["dataset_sha256"] is None
    [exact] = report["exact_duplicate_groups"]
    assert exact["train"] == manifest["train"][:1]
    assert exact["internal_val"] == manifest["internal_val"][:1]
    [near] = report["suspected_cross_split_pairs"]
    assert near["train"] == manifest["train"][1]
    assert near["internal_val"] == manifest["internal_val"][1]
    assert all(path.read_bytes() == data for path, data in original_bytes.items())


@pytest.mark.parametrize("payload", [[], {"format_version": 2}])
def test_checkpoint_rejects_valid_archive_with_wrong_schema(tmp_path, payload):
    checkpoint = tmp_path / "checkpoint.pth"
    save_checkpoint(checkpoint, payload)
    with pytest.raises(ValueError, match="version 1 pipeline checkpoint"):
        load_checkpoint(checkpoint)


@pytest.mark.parametrize(
    ("optimizer_name", "expected"), [("adam", 1.9), ("adamw", 1.96)]
)
def test_adam_decay_with_zero_task_gradient(optimizer_name, expected):
    config = replace(
        load_config("configs/baseline.yaml"),
        optimizer=optimizer_name,
        learning_rate=0.1,
        weight_decay=0.2,
    )
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(2.0)
    model.weight.grad = torch.zeros_like(model.weight)
    make_optimizer(model, config).step()
    assert model.weight.item() == pytest.approx(expected)

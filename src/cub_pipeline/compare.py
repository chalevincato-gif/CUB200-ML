"""Compare completed runs on the same internal split and epoch budget."""

import argparse
import csv
import json
import sys
from pathlib import Path

from .config import load_config
from .data import split_fingerprint


def comparison_rows(paths):
    reference = None
    rows = []
    for path in paths:
        path = Path(path)
        config = load_config(path / "config.yaml")
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        manifest = json.loads(
            (path / "split_manifest.json").read_text(encoding="utf-8")
        )
        fingerprint = split_fingerprint(manifest)
        if fingerprint != metadata["split_sha256"]:
            raise ValueError(f"Split manifest and metadata disagree in {path}")
        history = json.loads((path / "history.json").read_text(encoding="utf-8"))
        expected = list(range(1, config.epochs + 1))
        if [entry["epoch"] for entry in history["epochs"]] != expected:
            raise ValueError(f"Incomplete history in {path}")
        varied = {
            "name",
            "output_dir",
            "optimizer",
            "learning_rate",
            "weight_decay",
            "momentum",
        }
        controls = {
            key: value for key, value in config.resolved().items() if key not in varied
        }
        runtime = metadata["environment"]
        signature = (
            controls,
            fingerprint,
            metadata.get("dataset_sha256"),
            metadata["architecture"],
            runtime["device"],
            runtime["device_name"],
            runtime["cuda_build"],
            tuple(
                runtime["versions"][key]
                for key in ("python", "torch", "numpy", "Pillow")
            ),
        )
        if reference is not None and signature != reference:
            raise ValueError(f"Experiment controls, split or runtime differ in {path}")
        reference = signature
        for entry in history["epochs"]:
            rows.append(
                {
                    "run_id": metadata["run_id"],
                    "optimizer": config.optimizer,
                    "momentum": config.momentum,
                    "weight_decay": config.weight_decay,
                    "train_samples": metadata["train_samples"],
                    "scope": "capped_train" if config.train_per_class else "full_train",
                    "epoch": entry["epoch"],
                    "best_epoch": history["best_epoch"],
                    "learning_rate": entry["learning_rate"],
                    "next_learning_rate": entry["next_learning_rate"],
                    "train_loss": entry["train"]["loss"],
                    "train_accuracy": entry["train"]["accuracy"],
                    "internal_loss": entry["internal_val"]["loss"],
                    "internal_accuracy": entry["internal_val"]["accuracy"],
                    "generalization_gap": entry["generalization_gap"],
                    "epoch_seconds": entry["seconds"],
                    "total_seconds": history["total_seconds"],
                }
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    rows = comparison_rows(args.runs)
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()

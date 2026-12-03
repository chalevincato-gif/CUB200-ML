"""Evaluate a completed run's selected checkpoint or predict one JPEG."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from torch import nn

from src.cnn_model import BirdCNN
from src.data_utils import PROJECT_ROOT
from src.task1_svm import calculate_metrics, plt
from src.task2_dataset import discover_images, image_to_tensor
from src.train_cnn import plot_history

from .checkpoint import load_run_checkpoint
from .config import load_config
from .data import build_split, make_loader, verify_dataset
from .experiment import write_json


def load_model(path):
    checkpoint = load_run_checkpoint(path)
    settings = checkpoint["config"]
    model = BirdCNN(len(checkpoint["class_to_label"]), settings["dropout"])
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval(), checkpoint


@torch.inference_mode()
def infer(model, image, checkpoint):
    tensor = image_to_tensor(image, checkpoint["config"]).unsqueeze(0)
    confidence, label = model(tensor).softmax(1).max(1)
    names = {value: key for key, value in checkpoint["class_to_label"].items()}
    return {
        "category": names[label.item()],
        "label": label.item(),
        "confidence": confidence.item(),
    }


def plot_confusion(matrix, output):
    count = len(matrix)
    ticks = range(0, count, max(1, count // 20))
    fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
    heatmap = ax.imshow(matrix, cmap="Blues", vmin=0, interpolation="nearest")
    ax.set(
        xlabel="Predicted class ID", ylabel="True class ID", xticks=ticks, yticks=ticks
    )
    fig.colorbar(heatmap, ax=ax, label="Images")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def evaluate(run, *, official=False, confirm_final=False):
    run = Path(run)
    config = load_config(run / "config.yaml")
    latest = load_run_checkpoint(run / "latest.pth")
    if latest["epoch"] != config.epochs or latest["config"] != config.resolved():
        raise ValueError("Evaluation requires a completed pipeline run")
    model, checkpoint = load_model(run / "best.pth")
    selected = latest["best"]
    actual_weights = checkpoint["model_state_dict"]
    selected_weights = selected["model_state_dict"]
    if (
        checkpoint["epoch"] != latest["best_epoch"]
        or checkpoint["key"] != latest["best_key"]
        or checkpoint["config"] != latest["config"]
        or checkpoint["manifest"] != latest["manifest"]
        or checkpoint["class_to_label"] != latest["class_to_label"]
        or checkpoint.get("dataset_sha256") != latest.get("dataset_sha256")
        or actual_weights.keys() != selected_weights.keys()
        or any(
            not torch.equal(weight, selected_weights[name])
            for name, weight in actual_weights.items()
        )
    ):
        raise ValueError("Selected checkpoint and latest state disagree")
    mapping = checkpoint["class_to_label"]
    torch.set_num_threads(config.cpu_threads)
    training, samples, manifest = build_split(config)
    if manifest != checkpoint["manifest"]:
        raise ValueError("Internal split differs from the saved manifest")
    content_sha256 = verify_dataset(config, training, samples)
    if checkpoint.get("dataset_sha256") not in (None, content_sha256):
        raise ValueError(
            "Training or internal image contents differ from the saved run"
        )
    if official:
        if not confirm_final or config.train_per_class or config.num_classes != 200:
            raise ValueError(
                "Official evaluation requires a selected full-data run and --confirm-final"
            )
        if (PROJECT_ROOT / config.train_dir).resolve() != (
            PROJECT_ROOT / "data/train"
        ).resolve():
            raise ValueError("Official evaluation requires the course training split")
        samples, _ = discover_images(PROJECT_ROOT / "data/val", mapping)

    split = "official" if official else "internal"
    output = run / f"evaluation_{split}"
    output.mkdir(exist_ok=False)
    loader = make_loader(samples, config, torch.Generator().manual_seed(config.seed))
    names = sorted(mapping, key=mapping.get)
    truth, predictions = [], []
    loss = 0.0
    criterion = nn.CrossEntropyLoss(reduction="sum")
    start = perf_counter()
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images)
            if not torch.isfinite(logits).all():
                raise ValueError("Nonfinite evaluation logits")
            loss += criterion(logits, labels).item()
            truth.extend(labels.tolist())
            predictions.extend(logits.argmax(1).tolist())
    elapsed = perf_counter() - start
    metrics = calculate_metrics(np.asarray(truth), np.asarray(predictions), names)
    metrics.update(
        loss=loss / len(truth),
        evaluation_seconds=elapsed,
        samples=len(truth),
        split=split,
        checkpoint_epoch=checkpoint["epoch"],
        class_to_label=mapping,
        checkpoint_sha256=hashlib.sha256((run / "best.pth").read_bytes()).hexdigest(),
    )
    with Image.open(samples[0][0]) as image:
        write_json(
            output / "inference_example.json",
            {
                "sample_filename": samples[0][0].name,
                "true_class": names[truth[0]],
                **infer(model, image, checkpoint),
            },
        )
    plot_confusion(metrics["confusion_matrix"], output / "confusion_matrix.png")
    plot_history(latest["history"], output / "learning_curves.png")
    write_json(output / "metrics.json", metrics)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--official", action="store_true")
    parser.add_argument("--confirm-final", action="store_true")
    parser.add_argument(
        "--image", type=Path, help="Predict one image from the run's best checkpoint"
    )
    args = parser.parse_args()
    if args.image:
        if args.official or args.confirm_final:
            parser.error("--image cannot be combined with official evaluation")
        model, checkpoint = load_model(args.run / "best.pth")
        with Image.open(args.image) as image:
            print(json.dumps(infer(model, image, checkpoint), indent=2))
    else:
        print(
            evaluate(args.run, official=args.official, confirm_final=args.confirm_final)
        )


if __name__ == "__main__":
    main()

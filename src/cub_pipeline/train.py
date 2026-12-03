"""Train BirdCNN and resume at a completed epoch in a fresh run directory."""

import argparse
from copy import deepcopy
from time import perf_counter

import torch
import yaml
from torch import nn

from src.cnn_model import BirdCNN

from .checkpoint import load_run_checkpoint, save_checkpoint
from .config import load_config
from .data import build_split, make_loader, split_fingerprint, verify_dataset
from .experiment import create_run, environment, write_json
from .reproducibility import capture_rng, restore_rng, seed_everything


def make_optimizer(model, config):
    options = {"lr": config.learning_rate, "weight_decay": config.weight_decay}
    if config.optimizer == "sgd":
        return torch.optim.SGD(model.parameters(), momentum=config.momentum, **options)
    optimizer = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[config.optimizer]
    return optimizer(model.parameters(), **options)


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = correct = count = 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            if training:
                loss.backward()
                optimizer.step()
            count += len(labels)
            loss_sum += loss.item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
    return {"loss": loss_sum / count, "accuracy": correct / count, "samples": count}


def write_epoch_views(output, committed, *, write_best):
    history = committed["history"]
    best = committed["best"]
    if write_best:
        save_checkpoint(
            output / "best.pth",
            {**committed, **best, "history": history[: best["epoch"]]},
        )
    write_json(
        output / "history.json",
        {
            "epochs": history,
            "best_epoch": best["epoch"],
            "total_seconds": sum(row["seconds"] for row in history),
        },
    )


def train(config, resume=None, *, recover=False):
    if recover and resume is None:
        raise ValueError(
            "Recovery requires --resume with a committed latest checkpoint"
        )
    seed_everything(config)
    device = torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())

    training, internal, manifest = build_split(config)
    content_sha256 = verify_dataset(config, training, internal)
    settings = config.resolved()
    generators = {
        "train": torch.Generator().manual_seed(config.seed),
        "internal_val": torch.Generator().manual_seed(config.seed),
    }
    train_loader = make_loader(training, config, generators["train"], training=True)
    val_loader = make_loader(internal, config, generators["internal_val"])
    model = BirdCNN(config.num_classes, config.dropout).to(device)
    optimizer = make_optimizer(model, config)
    scheduler = None
    if config.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            factor=config.scheduler_factor,
            patience=config.scheduler_patience,
        )
    criterion = nn.CrossEntropyLoss()
    history = []
    best = None
    first_epoch = 1
    runtime = environment(device)
    if resume is not None:
        previous = load_run_checkpoint(resume)
        mutable = {"name", "epochs", "output_dir"}
        differences = [
            key
            for key in (settings.keys() | previous["config"].keys()) - mutable
            if settings.get(key) != previous["config"].get(key)
        ]
        if (
            differences
            or manifest != previous["manifest"]
            or runtime["device"] != previous["environment"]["device"]
        ):
            raise ValueError(
                f"Resume requires the original settings, device and split; changed settings: {sorted(differences)}"
            )
        previous_content = previous.get("dataset_sha256")
        if previous_content is not None and previous_content != content_sha256:
            raise ValueError(
                "Resume requires unchanged training and internal image contents"
            )
        # Older checkpoints have no evidence of the image bytes used in their history.
        content_sha256 = previous_content
        first_epoch = previous["epoch"] + 1
        if recover and config.epochs != previous["epoch"]:
            raise ValueError("Recovery requires epochs to equal the committed epoch")
        if not recover and config.epochs < first_epoch:
            raise ValueError(
                "epochs is the total target and must exceed the checkpoint epoch"
            )
        model.load_state_dict(previous["model_state_dict"])
        optimizer.load_state_dict(previous["optimizer_state_dict"])
        if scheduler is not None:
            scheduler.load_state_dict(previous["scheduler_state_dict"])
        history = previous["history"]
        best = previous["best"]
        restore_rng(previous["rng"], generators)

    output = create_run(config.output_dir, config.name)
    (output / "config.yaml").write_text(yaml.safe_dump(settings), encoding="utf-8")
    write_json(output / "split_manifest.json", manifest)
    metadata = {
        "run_id": output.name,
        "architecture": "BirdCNN",
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "train_samples": len(training),
        "internal_val_samples": len(internal),
        "split_sha256": split_fingerprint(manifest),
        "dataset_sha256": content_sha256,
        "environment": runtime,
        "resume_from": str(resume) if resume else None,
    }
    write_json(output / "metadata.json", metadata)
    print(f"Run directory {output}", flush=True)
    if recover:
        committed = {**previous, "config": settings}
        save_checkpoint(output / "latest.pth", committed)
        write_epoch_views(output, committed, write_best=True)
        return output
    for epoch in range(first_epoch, config.epochs + 1):
        start = perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        train_stats = run_epoch(model, train_loader, criterion, device, optimizer)
        val_stats = run_epoch(model, val_loader, criterion, device)
        if scheduler is not None:
            scheduler.step(val_stats["loss"])
        entry = {
            "epoch": epoch,
            "learning_rate": lr,
            "next_learning_rate": optimizer.param_groups[0]["lr"],
            "train": train_stats,
            "internal_val": val_stats,
            "generalization_gap": train_stats["accuracy"] - val_stats["accuracy"],
            "seconds": perf_counter() - start,
        }
        history.append(entry)
        key = (val_stats["accuracy"], -val_stats["loss"])
        state = {
            "epoch": epoch,
            "key": key,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict()
            if scheduler is not None
            else None,
            "rng": capture_rng(generators, device),
        }
        improved = best is None or key > best["key"]
        if improved:
            best = deepcopy(state)
        common = {
            "format_version": 1,
            "config": settings,
            "class_to_label": manifest["class_to_label"],
            "manifest": manifest,
            "dataset_sha256": content_sha256,
            "best_epoch": best["epoch"],
            "best_key": best["key"],
            "environment": runtime,
        }
        committed = {**common, **state, "best": best, "history": history}
        save_checkpoint(output / "latest.pth", committed)
        write_epoch_views(
            output, committed, write_best=improved or epoch == first_epoch
        )
        print(
            f"Epoch {epoch}/{config.epochs} train={train_stats['accuracy']:.3f} "
            f"internal={val_stats['accuracy']:.3f} time={entry['seconds']:.2f}s",
            flush=True,
        )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--resume", help="Pipeline checkpoint from a completed epoch")
    parser.add_argument(
        "--recover",
        action="store_true",
        help="Rebuild a run from its committed epoch without training",
    )
    parser.add_argument(
        "--track", action="store_true", help="Export the completed run to local MLflow"
    )
    args = parser.parse_args()
    if args.track:
        import mlflow  # noqa: F401  # Fail before training if tracking dependencies are absent.

        from .tracking import log_run

    output = train(load_config(args.config), args.resume, recover=args.recover)
    if args.track:
        print(f"MLflow run {log_run(output)}")


if __name__ == "__main__":
    main()

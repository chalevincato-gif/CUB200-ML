"""Train an original CPU CNN from scratch: python -m src.train_cnn.

The official validation split is evaluated once, after all 15 epochs. Only a
stratified holdout from data/train controls LR scheduling/checkpoint selection.
"""

import json
import os
import platform
import random
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .cnn_model import BirdCNN
from .data_utils import PROJECT_ROOT
from .task2_dataset import BirdImageDataset, discover_images, sample_manifest, stratified_split


CONFIG = {
    "seed": 42, "image_size": 96, "batch_size": 16, "max_epochs": 15,
    "learning_rate": 0.001, "weight_decay": 0.0001, "dropout": 0.4,
    "internal_val_fraction": 0.15, "cpu_threads": min(4, os.cpu_count() or 1),
    "num_workers": 0, "device": "cpu", "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5],
    "optimizer": "AdamW", "loss": "CrossEntropyLoss",
    "scheduler": "ReduceLROnPlateau(internal_val_loss, factor=0.5, patience=2)",
    "selection": "highest internal validation accuracy, then lowest internal validation loss",
    "initialization": "random Kaiming-normal Conv; normal(0,0.01) Linear; BatchNorm scale=1,bias=0",
    "pretrained": False,
}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model, loader, criterion, optimizer=None):
    """Sample-weighted loss/accuracy; evaluation uses no gradients/augmentation."""
    training = optimizer is not None
    model.train(training)
    loss_sum, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for batch_index, (images, labels) in enumerate(loader, 1):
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
            correct += (logits.argmax(dim=1) == labels).sum().item()
            if training and batch_index % 100 == 0:
                print(f"  batch {batch_index}/{len(loader)}: loss={loss_sum/count:.4f}, "
                      f"accuracy={correct/count:.4f}", flush=True)
    return {"loss": loss_sum / count, "accuracy": correct / count, "samples": count}


def verify_pipeline(training, internal, config):
    """Exercise real image loading, gradient flow and a real optimizer update."""
    seed_everything(config["seed"])
    train_set = BirdImageDataset(training, config, augment=True)
    image, label = train_set[0]
    assert image.shape == (3, 96, 96) and image.dtype == torch.float32
    assert torch.isfinite(image).all() and 0 <= label < 200
    loader = DataLoader(train_set, batch_size=config["batch_size"], num_workers=0)
    images, labels = next(iter(loader))
    model = BirdCNN(dropout=config["dropout"])
    # Identical seeds reproduce weights; a different seed changes them.
    initial = model.features[0].weight.detach().clone()
    torch.manual_seed(config["seed"] + 1)
    alternative = BirdCNN(dropout=config["dropout"])
    assert not torch.equal(initial, alternative.features[0].weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                 weight_decay=config["weight_decay"])
    start = perf_counter()
    logits = model(images)
    assert logits.shape == (len(labels), 200)
    loss = nn.CrossEntropyLoss()(logits, labels)
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in gradients)
    assert model.features[0].weight.grad.abs().sum() > 0
    optimizer.step()
    assert not torch.equal(initial, model.features[0].weight)
    assert not ({p for p, _ in training} & {p for p, _ in internal})
    assert {label for _, label in training} == set(range(200))
    assert {label for _, label in internal} == set(range(200))
    report = {"dataset_sample_shape": list(image.shape), "batch_shape": list(images.shape),
              "output_shape": list(logits.shape), "sample_dtype": str(image.dtype),
              "finite_gradients": True, "optimizer_updated_parameters": True,
              "random_initialization_verified": True, "pretrained": False,
              "disjoint_stratified_subsets": True,
              "parameter_count": sum(p.numel() for p in model.parameters()),
              "forward_backward_update_seconds": perf_counter() - start}
    print("Preflight: " + json.dumps(report), flush=True)
    return report


def save_json(path, value):
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)


def plot_history(history, path):
    from .task1_svm import plt
    epochs = [entry["epoch"] for entry in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for split in ("train", "internal_val"):
        axes[0].plot(epochs, [entry[split]["loss"] for entry in history], label=split)
        axes[1].plot(epochs, [entry[split]["accuracy"] for entry in history], label=split)
    for ax, title in zip(axes, ("Cross-entropy loss", "Accuracy")):
        ax.set(xlabel="Epoch", title=title)
        ax.legend()
        ax.grid(alpha=0.25)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    config = CONFIG.copy()
    torch.set_num_threads(config["cpu_threads"])
    seed_everything(config["seed"])
    output = PROJECT_ROOT / "outputs/task2"
    output.mkdir(parents=True, exist_ok=True)
    # Refuse to overwrite an existing experiment's weights or results.
    if any((output / name).exists() for name in ("best_model.pth", "training_history.json", "results.json")):
        raise FileExistsError("Existing Task 2 experiment found; preserve or move it before a new run")
    samples, mapping = discover_images(PROJECT_ROOT / "data/train")
    training, internal = stratified_split(samples, config["internal_val_fraction"], config["seed"])
    save_json(output / "split_manifest.json", {"class_to_label": mapping,
              "train": sample_manifest(training), "internal_val": sample_manifest(internal)})
    verification = verify_pipeline(training, internal, config)
    save_json(output / "verification.json", verification)
    # Discard preflight parameters and reset RNGs before actual training.
    seed_everything(config["seed"])
    generator = torch.Generator().manual_seed(config["seed"])
    train_loader = DataLoader(BirdImageDataset(training, config, augment=True),
                              batch_size=config["batch_size"], shuffle=True, generator=generator,
                              num_workers=0)
    val_loader = DataLoader(BirdImageDataset(internal, config),
                            batch_size=config["batch_size"], shuffle=False, num_workers=0)
    model = BirdCNN(dropout=config["dropout"]).to("cpu")
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                 weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    criterion = nn.CrossEntropyLoss()
    history, best_key, best_epoch = [], (-1.0, float("-inf")), None
    metadata = {"config": config, "class_to_label": mapping,
                "train_samples": len(training), "internal_val_samples": len(internal),
                "official_train_samples": len(samples), "epochs": history,
                "versions": {"python": platform.python_version(), "torch": str(torch.__version__)}}
    print(f"CPU threads={config['cpu_threads']}; train={len(training)}, "
          f"internal_val={len(internal)}, categories={len(mapping)}", flush=True)
    start = perf_counter()
    for epoch in range(1, config["max_epochs"] + 1):
        epoch_start = perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        train_stats = run_epoch(model, train_loader, criterion, optimizer)
        val_stats = run_epoch(model, val_loader, criterion)
        scheduler.step(val_stats["loss"])
        key = (val_stats["accuracy"], -val_stats["loss"])
        if key > best_key:
            best_key, best_epoch = key, epoch
            torch.save({"model_state_dict": model.state_dict(), "config": config,
                        "class_to_label": mapping, "epoch": epoch,
                        "internal_val_accuracy": val_stats["accuracy"],
                        "internal_val_loss": val_stats["loss"]}, output / "best_model.pth")
        entry = {"epoch": epoch, "learning_rate": lr, "train": train_stats,
                 "internal_val": val_stats, "seconds": perf_counter() - epoch_start}
        history.append(entry)
        metadata.update(best_epoch=best_epoch, training_seconds=perf_counter() - start)
        save_json(output / "training_history.json", metadata)
        print(f"Epoch {epoch:02d}/{config['max_epochs']}: train loss={train_stats['loss']:.4f}, "
              f"acc={train_stats['accuracy']:.4f}; internal val loss={val_stats['loss']:.4f}, "
              f"acc={val_stats['accuracy']:.4f}; lr={lr:g}; seconds={entry['seconds']:.1f}; "
              f"best={best_epoch}", flush=True)
    plot_history(history, output / "training_curve.png")
    from .evaluate_cnn import evaluate_checkpoint, predict_image
    results = evaluate_checkpoint(output / "best_model.pth", output)
    # Exercise independent image inference and compare it with batch evaluation.
    from PIL import Image
    official_samples, _ = discover_images(PROJECT_ROOT / "data/val", mapping)
    with Image.open(official_samples[0][0]) as image:
        prediction = predict_image(image, output / "best_model.pth")
    assert prediction["label"] == results["predictions"][0]
    save_json(output / "inference_example.json", {"image": official_samples[0][0].relative_to(PROJECT_ROOT).as_posix(),
                                               **prediction})
    print(f"Training completed in {metadata['training_seconds']:.1f}s; "
          f"best epoch={best_epoch}; inference test={prediction}", flush=True)


if __name__ == "__main__":
    main()

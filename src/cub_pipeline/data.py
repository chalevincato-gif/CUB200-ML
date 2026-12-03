"""Build a train-only split and independent loader RNG streams."""

import hashlib
import json
import random

from torch.utils.data import DataLoader

from src.data_utils import PROJECT_ROOT
from src.task2_dataset import BirdImageDataset, discover_images, stratified_split

from .reproducibility import seed_worker


def split_fingerprint(manifest):
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def dataset_fingerprint(training, internal):
    """Hash ordered image contents and reject byte-identical split overlap."""
    digest = hashlib.sha256()
    training_hashes = set()
    for split, samples in (("train", training), ("internal_val", internal)):
        digest.update(split.encode())
        for path, _ in samples:
            with path.open("rb") as image:
                image_hash = hashlib.file_digest(image, "sha256").digest()
            if split == "train":
                training_hashes.add(image_hash)
            elif image_hash in training_hashes:
                raise ValueError(
                    f"Training and internal validation share image bytes: {path}"
                )
            digest.update(image_hash)
    return digest.hexdigest()


def verify_dataset(config, training, internal):
    digest = dataset_fingerprint(training, internal)
    if config.dataset_sha256 is not None and digest != config.dataset_sha256:
        raise ValueError(
            "Reviewed dataset image contents differ from the pinned SHA-256"
        )
    return digest


def reviewed_split(config, root, mapping, samples):
    path = PROJECT_ROOT / config.split_manifest
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or set(manifest) != {
        "class_to_label",
        "train",
        "internal_val",
    }:
        raise ValueError("Invalid reviewed split manifest")
    if split_fingerprint(manifest) != config.split_sha256:
        raise ValueError("Reviewed split manifest differs from the pinned SHA-256")
    if split_fingerprint(manifest["class_to_label"]) != split_fingerprint(mapping):
        raise ValueError("Reviewed class mapping differs from indexed species")
    index = {
        path.relative_to(root).as_posix(): (path, label) for path, label in samples
    }
    seen = set()
    subsets = []
    for split in ("train", "internal_val"):
        rows = manifest[split]
        if not isinstance(rows, list):
            raise ValueError(f"Invalid reviewed rows in {split}")
        subset = []
        for row in rows:
            if not isinstance(row, dict) or set(row) != {"path", "label"}:
                raise ValueError(f"Invalid reviewed row in {split}")
            name, label = row["path"], row["label"]
            if (
                type(name) is not str
                or name not in index
                or type(label) is not int
                or index[name][1] != label
            ):
                raise ValueError(f"Invalid reviewed path or label in {split}: {name!r}")
            if name in seen:
                raise ValueError(f"Duplicate reviewed path: {name}")
            seen.add(name)
            subset.append(index[name])
        if {label for _, label in subset} != set(mapping.values()):
            raise ValueError(f"Reviewed {split} must cover every class")
        subsets.append(subset)
    return *subsets, manifest


def build_split(config):
    root = (PROJECT_ROOT / config.train_dir).resolve()
    holdout = (PROJECT_ROOT / "data/val").resolve()
    if root.is_relative_to(holdout) or holdout.is_relative_to(root):
        raise ValueError("Training directory overlaps the course holdout")
    folders = sorted(path.name for path in root.iterdir() if path.is_dir())
    if len(folders) != config.num_classes:
        raise ValueError(f"Expected {config.num_classes} classes in {root}")
    mapping = {name: label for label, name in enumerate(folders)}
    samples, _ = discover_images(root, mapping)
    for path, _ in samples:
        if path.resolve() != path:
            raise ValueError(
                f"Training may not follow links outside the indexed path: {path}"
            )
    if config.split_manifest is not None:
        return reviewed_split(config, root, mapping, samples)
    training, internal = stratified_split(
        samples, config.internal_val_fraction, config.seed
    )
    if config.train_per_class:
        rng = random.Random(config.seed)
        grouped = {label: [] for label in mapping.values()}
        for sample in training:
            grouped[sample[1]].append(sample)
        training = [
            sample
            for group in grouped.values()
            for sample in rng.sample(group, min(config.train_per_class, len(group)))
        ]
    manifest = {"class_to_label": mapping}
    for name, subset in (("train", training), ("internal_val", internal)):
        manifest[name] = [
            {"path": path.relative_to(root).as_posix(), "label": label}
            for path, label in subset
        ]
    return training, internal, manifest


def make_loader(samples, config, generator, *, training=False):
    settings = config.resolved()
    return DataLoader(
        BirdImageDataset(samples, settings, augment=training and config.augment),
        batch_size=config.batch_size,
        shuffle=training,
        num_workers=config.num_workers,
        worker_init_fn=seed_worker,
        generator=generator,
    )

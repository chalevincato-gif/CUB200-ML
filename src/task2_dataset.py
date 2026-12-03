"""Lazy JPG loading and a seeded stratified split of official training data."""

from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch
from torch.utils.data import Dataset

from .data_utils import PROJECT_ROOT


def discover_images(root: Path, class_to_label: dict[str, int] | None = None):
    """Index image paths without loading pixels; mapping comes only from train."""
    folders = sorted(path.name for path in root.iterdir() if path.is_dir())
    if class_to_label is None:
        if len(folders) != 200:
            raise ValueError(f"Expected 200 categories, got {len(folders)} in {root}")
        class_to_label = {name: index for index, name in enumerate(folders)}
    if set(folders) != set(class_to_label):
        raise ValueError(f"Category names do not match training mapping: {root}")
    samples = []
    for name, label in class_to_label.items():
        files = sorted(path for path in (root / name).iterdir()
                       if path.is_file() and path.suffix.lower() == ".jpg")
        if not files:
            raise ValueError(f"No JPG images in {root / name}")
        samples.extend((path, label) for path in files)
    return samples, class_to_label


def stratified_split(samples, fraction: float = 0.15, seed: int = 42):
    """Reserve at least one image per class; never inspect official val images."""
    if not 0 < fraction < 1:
        raise ValueError("Internal validation fraction must lie between 0 and 1")
    rng = random.Random(seed)
    grouped = {}
    for sample in samples:
        grouped.setdefault(sample[1], []).append(sample)
    training, validation = [], []
    for label in sorted(grouped):
        group = grouped[label].copy()
        if len(group) < 2:
            raise ValueError(f"Need at least two training images for class {label}")
        rng.shuffle(group)
        count = min(len(group) - 1, max(1, round(len(group) * fraction)))
        validation.extend(group[:count])
        training.extend(group[count:])
    return training, validation


def image_to_tensor(image: Image.Image, config: dict, augment: bool = False):
    """RGB resize, mild PIL augmentation, then fixed per-channel normalization.

    Mean/std of 0.5 are fixed constants, not estimates from any validation data.
    Pixels are decoded only for the requested sample; no image cache is kept.
    """
    image = image.convert("RGB").resize((config["image_size"], config["image_size"]),
                                        Image.Resampling.BILINEAR)
    if augment:
        if random.random() < 0.5:
            image = ImageOps.mirror(image)
        enhancers = [ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color]
        random.shuffle(enhancers)
        for enhancer in enhancers:
            image = enhancer(image).enhance(random.uniform(0.9, 1.1))
    array = np.array(image, dtype=np.float32, copy=True) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
    mean = torch.tensor(config["mean"], dtype=torch.float32)[:, None, None]
    std = torch.tensor(config["std"], dtype=torch.float32)[:, None, None]
    return (tensor - mean) / std


class BirdImageDataset(Dataset):
    """Custom image dataset with independent train/evaluation transforms."""

    def __init__(self, samples, config: dict, augment: bool = False):
        self.samples = list(samples)
        self.config = config
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            tensor = image_to_tensor(image, self.config, self.augment)
        return tensor, label


def sample_manifest(samples):
    return [{"path": path.relative_to(PROJECT_ROOT).as_posix(), "label": label}
            for path, label in samples]

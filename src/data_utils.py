"""Load only selected CUB feature vectors; never read image data."""

from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def select_classes(train_dir: Path, count: int = 10) -> dict[str, int]:
    """Assign labels by lexicographically sorted category directory names."""
    names = sorted(path.name for path in train_dir.iterdir() if path.is_dir())
    if len(names) < count:
        raise ValueError(f"Expected at least {count} categories in {train_dir}")
    return {name: label for label, name in enumerate(names[:count])}


def load_features(
    split_dir: Path,
    class_to_label: dict[str, int],
    expected_dim: int | None = None,
    expected_dtype: torch.dtype | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, int], torch.dtype]:
    """Validate each selected 1-D floating tensor and return features and labels.

    Training establishes the feature width and dtype; validation must match both.
    Only .pt files from the supplied class mapping are loaded, one at a time.
    """
    features, labels, paths = [], [], []
    counts = {}
    for name, label in class_to_label.items():
        directory = split_dir / name
        if not directory.is_dir():
            raise ValueError(f"Missing category directory: {directory}")
        files = sorted(directory.glob('*.pt'))
        if not files:
            raise ValueError(f"No feature vectors in {directory}")
        counts[name] = len(files)
        for path in files:
            tensor = torch.load(path, map_location="cpu", weights_only=True)
            if not isinstance(tensor, torch.Tensor):
                raise ValueError(f"{path}: expected a tensor")
            if tensor.layout != torch.strided or tensor.ndim != 1 or tensor.numel() == 0:
                raise ValueError(f"{path}: expected a nonempty dense 1-D vector")
            if tensor.dtype not in (torch.float16, torch.float32, torch.float64, torch.bfloat16):
                raise ValueError(f"{path}: unsupported feature dtype {tensor.dtype}")
            if expected_dim is None:
                expected_dim = tensor.numel()
            if expected_dtype is None:
                expected_dtype = tensor.dtype
            if tensor.numel() != expected_dim or tensor.dtype != expected_dtype:
                raise ValueError(f"{path}: inconsistent width/dtype: {tensor.shape}, {tensor.dtype}")
            if not torch.isfinite(tensor).all().item():
                raise ValueError(f"{path}: nonfinite feature values")
            features.append(tensor.detach().to(torch.float64).numpy())
            labels.append(label)
            paths.append(path.relative_to(PROJECT_ROOT).as_posix())
    if not features:
        raise ValueError(f"No features loaded from {split_dir}")
    return np.stack(features), np.asarray(labels, dtype=np.int64), paths, counts, expected_dtype

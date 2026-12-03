"""Read the reference YAML and validate experiment overrides."""

import math
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml

from src.data_utils import PROJECT_ROOT


@dataclass(frozen=True)
class Config:
    name: str
    train_dir: str
    output_dir: str
    num_classes: int
    seed: int
    image_size: int
    batch_size: int
    epochs: int
    learning_rate: float
    weight_decay: float
    momentum: float
    optimizer: str
    scheduler: str
    scheduler_factor: float
    scheduler_patience: int
    dropout: float
    augment: bool
    num_workers: int
    cpu_threads: int
    device: str
    internal_val_fraction: float
    train_per_class: int
    deterministic: bool
    split_manifest: str | None = None
    split_sha256: str | None = None
    dataset_sha256: str | None = None

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if field.type == (str | None):
                if value is not None and (type(value) is not str or not value.strip()):
                    raise ValueError(f"{field.name} must be a nonempty string")
                continue
            allowed = (float, int) if field.type is float else (field.type,)
            if type(value) not in allowed:
                raise ValueError(f"{field.name} must be {field.type.__name__}")
            if field.type is float and not math.isfinite(value):
                raise ValueError(f"{field.name} must be finite")
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", self.name):
            raise ValueError(
                "name must be 1–64 letters, digits, hyphens or underscores"
            )
        if not self.train_dir.strip() or not self.output_dir.strip():
            raise ValueError("train_dir and output_dir must be nonempty")
        if not 0 <= self.seed < 2**32:
            raise ValueError("seed must fit NumPy's unsigned 32-bit range")
        if min(self.epochs, self.batch_size, self.cpu_threads) < 1:
            raise ValueError("epochs, batch_size and cpu_threads must be positive")
        if self.image_size < 16 or self.num_classes < 2:
            raise ValueError(
                "image_size must be at least 16 and num_classes at least 2"
            )
        if min(self.num_workers, self.scheduler_patience, self.train_per_class) < 0:
            raise ValueError(
                "num_workers, scheduler_patience and train_per_class must be nonnegative"
            )
        if self.optimizer not in {"sgd", "adam", "adamw"} or self.scheduler not in {
            "plateau",
            "none",
        }:
            raise ValueError("Unsupported optimizer or scheduler")
        if not 0 <= self.momentum < 1 or (self.momentum and self.optimizer != "sgd"):
            raise ValueError("momentum must be in [0, 1) and applies only to SGD")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError(
                "learning_rate must be positive and weight_decay nonnegative"
            )
        if not 0 <= self.dropout < 1 or not 0 < self.scheduler_factor < 1:
            raise ValueError("dropout must be in [0, 1) and scheduler_factor in (0, 1)")
        if not 0 < self.internal_val_fraction < 1:
            raise ValueError("internal_val_fraction must be in (0, 1)")
        if not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", self.device):
            raise ValueError("device must be cpu, cuda, or cuda:<index>")
        pins = (self.split_manifest, self.split_sha256, self.dataset_sha256)
        if any(pins) and (
            not all(pins)
            or self.train_per_class
            or not all(re.fullmatch(r"[0-9a-f]{64}", pin) for pin in pins[1:])
        ):
            raise ValueError(
                "A reviewed split requires a manifest, both SHA-256 pins and no training cap"
            )

    def resolved(self):
        return {
            **{key: value for key, value in asdict(self).items() if value is not None},
            "mean": [0.5] * 3,
            "std": [0.5] * 3,
        }


def load_config(path):
    def read(file):
        value = yaml.safe_load(Path(file).read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError(f"Expected a mapping in {file}")
        return value

    overrides = read(path)
    for key in ("mean", "std"):
        if key in overrides and overrides.pop(key) != [0.5] * 3:
            raise ValueError(f"{key} must match the coursework normalization")
    unknown = overrides.keys() - {field.name for field in fields(Config)}
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(map(str, unknown))}")
    return Config(**(read(PROJECT_ROOT / "configs/baseline.yaml") | overrides))

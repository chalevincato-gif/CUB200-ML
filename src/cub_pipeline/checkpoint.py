"""Write complete epoch boundaries and load tensor-only checkpoints."""

import os
import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


def save_checkpoint(path, state):
    path = Path(path)
    stream = NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_checkpoint(path):
    with Path(path).open("rb") as stream:
        if stream.read(4) != b"PK\x03\x04":
            raise ValueError(f"Unreadable pipeline checkpoint: {path}")
        stream.seek(0)
        try:
            checkpoint = torch.load(stream, map_location="cpu", weights_only=True)
        except (
            EOFError,
            pickle.UnpicklingError,
            RuntimeError,
            ValueError,
            IndexError,
        ) as error:
            raise ValueError(f"Unreadable pipeline checkpoint: {path}") from error
    if not isinstance(checkpoint, dict) or checkpoint.get("format_version") != 1:
        raise ValueError("Expected a version 1 pipeline checkpoint")
    return checkpoint


def load_run_checkpoint(path):
    """Load a committed epoch or a complete best-epoch branch point."""
    state = load_checkpoint(path)
    required = {
        "config",
        "class_to_label",
        "manifest",
        "environment",
        "history",
        "best",
        "best_epoch",
        "best_key",
    }
    epoch_fields = {
        "epoch",
        "key",
        "model_state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "rng",
    }
    if not required | epoch_fields <= state.keys():
        raise ValueError(f"Incomplete pipeline checkpoint: {path}")
    best = state["best"]
    history = state["history"]
    if (
        not isinstance(best, dict)
        or not epoch_fields <= best.keys()
        or type(state["epoch"]) is not int
        or type(best["epoch"]) is not int
        or not 1 <= best["epoch"] <= state["epoch"]
        or state["best_epoch"] != best["epoch"]
        or state["best_key"] != best["key"]
        or not isinstance(history, list)
        or len(history) != state["epoch"]
        or any(
            not isinstance(row, dict) or row.get("epoch") != epoch
            for epoch, row in enumerate(history, 1)
        )
        or any(
            not isinstance(state[key], dict)
            for key in ("config", "manifest", "class_to_label", "environment")
        )
        or any(
            not isinstance(part["model_state_dict"], dict)
            or not isinstance(part["optimizer_state_dict"], dict)
            or not isinstance(part["rng"], dict)
            or not {"python", "numpy", "torch", "cuda", "loaders"} <= part["rng"].keys()
            for part in (state, best)
        )
    ):
        raise ValueError(f"Incomplete or inconsistent pipeline checkpoint: {path}")
    return state

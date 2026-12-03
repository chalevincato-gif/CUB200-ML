"""Run directories and portable experiment metadata."""

import json
import os
import platform
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from uuid import uuid4

import torch

from src.data_utils import PROJECT_ROOT


def create_run(output_dir, name):
    base = (PROJECT_ROOT / output_dir).resolve()
    protected = (
        "data",
        "outputs",
        "report",
        "submission",
        "src",
        "configs",
        "docs",
        ".git",
        ".publication-git",
        ".venv",
        ".github",
        ".agents",
        ".codex",
        ".aws",
    )
    if any(
        base.is_relative_to((PROJECT_ROOT / directory).resolve())
        for directory in protected
    ):
        raise ValueError("Choose an output directory outside protected project files")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    path = base / f"{name}-{stamp}-{uuid4().hex[:10]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_json(path, value):
    temporary = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(value, indent=2, allow_nan=False), encoding="utf-8"
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def environment(device):
    versions = {"python": platform.python_version(), "torch": str(torch.__version__)}
    for package in (
        "numpy",
        "Pillow",
        "PyYAML",
        "matplotlib",
        "scikit-learn",
        "mlflow",
    ):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return {
        "versions": versions,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_threads": torch.get_num_threads(),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "CPU",
        "cuda_build": torch.version.cuda,
    }

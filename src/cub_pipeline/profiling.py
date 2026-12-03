"""Measure bounded CPU training steps and export a PyTorch profiler trace."""

import argparse
from dataclasses import replace
from statistics import mean
from time import perf_counter

import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile, record_function

from src.cnn_model import BirdCNN

from .config import load_config
from .data import build_split, make_loader
from .experiment import create_run, environment, write_json
from .reproducibility import seed_everything
from .train import make_optimizer


def batches(loader):
    while True:
        yield from loader


def steps(model, optimizer, loader, count):
    criterion = nn.CrossEntropyLoss()
    iterator = batches(loader)
    rows = []
    for _ in range(count):
        start = perf_counter()
        with record_function("load_batch"):
            images, labels = next(iterator)
        loaded = perf_counter()
        with record_function("forward_and_loss"):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
        forward = perf_counter()
        with record_function("backward"):
            loss.backward()
        backward = perf_counter()
        with record_function("optimizer_step"):
            optimizer.step()
        end = perf_counter()
        rows.append(
            {
                "data_seconds": loaded - start,
                "forward_seconds": forward - loaded,
                "backward_seconds": backward - forward,
                "optimizer_seconds": end - backward,
                "step_seconds": end - start,
                "samples": len(labels),
            }
        )
    return rows


def benchmark(config, *, measured_steps=8, profile_trace=True):
    if config.device != "cpu" or measured_steps < 1:
        raise ValueError("Benchmark requires CPU and a positive step count")
    seed_everything(config)
    training, _, _ = build_split(config)
    loader = make_loader(
        training, config, torch.Generator().manual_seed(config.seed), training=True
    )
    model = BirdCNN(config.num_classes, config.dropout)
    optimizer = make_optimizer(model, config)
    steps(model, optimizer, loader, 2)
    rows = steps(model, optimizer, loader, measured_steps)
    seconds = sum(row["step_seconds"] for row in rows)
    samples = sum(row["samples"] for row in rows)
    output = create_run(config.output_dir, "profile")
    summary = {
        "config": config.resolved(),
        "environment": environment(torch.device("cpu")),
        "warmup_steps": 2,
        "measured_steps": measured_steps,
        "mean_seconds": {
            name: mean(row[name] for row in rows)
            for name in rows[0]
            if name.endswith("_seconds")
        },
        "samples_per_second": samples / seconds,
        "samples": samples,
        "measured_seconds": seconds,
        "batches_per_epoch": len(loader),
        "estimated_train_epoch_seconds": seconds / measured_steps * len(loader),
        "observed_train_epoch_seconds": sum(
            row["step_seconds"] for row in rows[: len(loader)]
        )
        if measured_steps >= len(loader)
        else None,
        "training_samples": len(training),
    }
    if profile_trace:
        with profile(
            activities=[ProfilerActivity.CPU], profile_memory=True, record_shapes=True
        ) as trace:
            steps(model, optimizer, loader, 2)
        trace.export_chrome_trace(str(output / "trace.json"))
        averages = trace.key_averages()
        (output / "operators.txt").write_text(
            averages.table(sort_by="self_cpu_time_total", row_limit=25),
            encoding="utf-8",
        )
        summary["positive_self_cpu_allocation_bytes"] = sum(
            max(row.self_cpu_memory_usage, 0) for row in averages
        )
    write_json(output / "benchmark.json", summary)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--threads", type=int, nargs="+")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--no-trace", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    for threads in args.threads or [config.cpu_threads]:
        batch_size = config.batch_size if args.batch_size is None else args.batch_size
        candidate = replace(config, cpu_threads=threads, batch_size=batch_size)
        print(
            benchmark(
                candidate, measured_steps=args.steps, profile_trace=not args.no_trace
            )
        )


if __name__ == "__main__":
    main()

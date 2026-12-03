"""Log a completed local run to MLflow, including per-epoch metric history."""

import argparse
import json
from pathlib import Path

from src.data_utils import PROJECT_ROOT

from .config import load_config
from .experiment import write_json


def log_run(output, tracking_dir=None):
    import mlflow
    from mlflow.exceptions import MlflowException
    from mlflow.tracking import MlflowClient

    output = Path(output)
    config = load_config(output / "config.yaml")
    history = json.loads((output / "history.json").read_text(encoding="utf-8"))
    if [row["epoch"] for row in history["epochs"]] != list(range(1, config.epochs + 1)):
        raise ValueError("MLflow export requires a completed run")
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    directory = Path(tracking_dir or PROJECT_ROOT / "runs").resolve()
    directory.mkdir(parents=True, exist_ok=True)
    uri = f"sqlite:///{(directory / 'mlflow.db').as_posix()}"
    client = MlflowClient(tracking_uri=uri)
    experiment_name = "CUB-200 BirdCNN"
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        try:
            experiment_id = client.create_experiment(
                experiment_name, artifact_location=(directory / "mlartifacts").as_uri()
            )
        except MlflowException:
            experiment = client.get_experiment_by_name(experiment_name)
            if experiment is None:
                raise
            experiment_id = experiment.experiment_id
    else:
        experiment_id = experiment.experiment_id

    previous = client.search_runs(
        [experiment_id], filter_string=f"tags.local_run_id = '{output.name}'"
    )
    for item in previous:
        if item.info.status == "FINISHED":
            write_json(
                output / "mlflow.json",
                {
                    "run_id": item.info.run_id,
                    "tracking_uri": uri,
                    "version": mlflow.__version__,
                },
            )
            return item.info.run_id

    run = client.create_run(
        experiment_id,
        run_name=output.name,
        tags={
            "local_run_id": output.name,
            "mlflow.note.content": "Selection uses internal validation.",
        },
    )
    run_id = run.info.run_id
    try:
        params = {
            **config.resolved(),
            **{
                key: metadata[key]
                for key in (
                    "architecture",
                    "parameters",
                    "train_samples",
                    "internal_val_samples",
                    "split_sha256",
                )
            },
        }
        if metadata.get("dataset_sha256") is not None:
            params["dataset_sha256"] = metadata["dataset_sha256"]
        for key, value in params.items():
            client.log_param(run_id, key, value)
        for row in history["epochs"]:
            metrics = {
                "train_loss": row["train"]["loss"],
                "train_accuracy": row["train"]["accuracy"],
                "internal_val_loss": row["internal_val"]["loss"],
                "internal_val_accuracy": row["internal_val"]["accuracy"],
                "epoch_seconds": row["seconds"],
                "learning_rate": row["learning_rate"],
                "next_learning_rate": row["next_learning_rate"],
                "generalization_gap": row["generalization_gap"],
            }
            for key, value in metrics.items():
                client.log_metric(run_id, key, value, step=row["epoch"])
        client.log_metric(run_id, "total_seconds", history["total_seconds"])
        client.log_metric(run_id, "best_epoch", history["best_epoch"])
        for filename in (
            "config.yaml",
            "metadata.json",
            "split_manifest.json",
            "history.json",
            "best.pth",
        ):
            client.log_artifact(run_id, str(output / filename))
    except Exception:
        client.set_terminated(run_id, "FAILED")
        raise
    client.set_terminated(run_id, "FINISHED")
    write_json(
        output / "mlflow.json",
        {"run_id": run_id, "tracking_uri": uri, "version": mlflow.__version__},
    )
    return run_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    for output in args.runs:
        print(f"{output.name}: {log_run(output)}")


if __name__ == "__main__":
    main()

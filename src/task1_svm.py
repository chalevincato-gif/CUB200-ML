"""Run Task 1 with `python -m src.task1_svm` from the project directory.

Sklearn is used only for standardization and one-vs-rest SVM fitting/prediction.
Metrics are computed here using NumPy. Validation never fits preprocessing or
selects hyperparameters. Saved pickle files are intended for trusted local use.
"""

import json
import os
import pickle
import platform
import tempfile
from time import perf_counter

# Keep Matplotlib's disposable font cache out of restricted user directories.
_plot_cache = tempfile.TemporaryDirectory(prefix="cub-task1-mpl-")
os.environ["MPLCONFIGDIR"] = _plot_cache.name

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
import torch
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

from .data_utils import PROJECT_ROOT, load_features, select_classes


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, names: list[str]) -> dict:
    """Compute multiclass metrics; undefined precision/recall is set to zero.

    Confusion matrix rows are true labels and columns are predicted labels.
    Report macro and support-weighted averages alongside per-class scores.
    """
    matrix = np.zeros((len(names), len(names)), dtype=np.int64)
    np.add.at(matrix, (y_true, y_pred), 1)
    tp = matrix.diagonal().astype(float)
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted != 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support != 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(tp), where=(precision + recall) != 0)
    scores = {"precision": precision, "recall": recall, "f1": f1}
    return {
        "accuracy": float(tp.sum() / len(y_true)),
        "macro_avg": {key: float(value.mean()) for key, value in scores.items()},
        "weighted_avg": {key: float(np.dot(value, support) / support.sum())
                         for key, value in scores.items()},
        "per_class": {name: {**{key: float(value[i]) for key, value in scores.items()},
                             "support": int(support[i])} for i, name in enumerate(names)},
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_axes": "rows=true, columns=predicted",
        "zero_division": 0,
    }


def save_confusion_matrix(matrix: list, names: list[str], title: str, path) -> None:
    """Save an annotated confusion matrix in the shared class order."""
    matrix = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(12, 10), layout="constrained")
    plot = ax.imshow(matrix, cmap="Blues", vmin=0)
    fig.colorbar(plot, ax=ax, label="Samples")
    ax.set(xticks=range(len(names)), yticks=range(len(names)),
           xticklabels=names, yticklabels=names, xlabel="Predicted category",
           ylabel="True category", title=title)
    plt.setp(ax.get_xticklabels(), rotation=60, ha="right", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)
    for row in range(len(names)):
        for col in range(len(names)):
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center",
                    color="white" if matrix[row, col] > matrix.max() / 2 else "black")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    """Load selected splits, fit training-only scaling, train and evaluate SVMs."""
    np.random.seed(42)
    torch.manual_seed(42)
    output = PROJECT_ROOT / "outputs" / "task1"
    output.mkdir(parents=True, exist_ok=True)
    mapping = select_classes(PROJECT_ROOT / "data" / "train")
    names = list(mapping)
    x_train, y_train, train_paths, train_counts, dtype = load_features(
        PROJECT_ROOT / "data" / "train", mapping)
    x_val, y_val, val_paths, val_counts, _ = load_features(
        PROJECT_ROOT / "data" / "val", mapping, x_train.shape[1], dtype)
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_val = scaler.transform(x_val)
    if not np.isfinite(x_train).all() or not np.isfinite(x_val).all():
        raise ValueError("Nonfinite standardized features")
    print(f"Training samples: {len(y_train)}; validation samples: {len(y_val)}", flush=True)
    print(f"Feature width: {x_train.shape[1]}; source dtype: {dtype}", flush=True)
    results = {
        "seed": 42,
        "class_selection": "First 10 category directory names in lexicographic order (including numeric prefixes)",
        "class_to_label": mapping,
        "train_samples": len(y_train), "val_samples": len(y_val),
        "train_class_counts": train_counts, "val_class_counts": val_counts,
        "feature_dim": x_train.shape[1], "source_dtype": str(dtype),
        "preprocessing": "StandardScaler fit only on training features; float64 computation",
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "numpy": np.__version__, "sklearn": sklearn.__version__},
        "models": {},
    }
    classifiers = {
        "linear_svm": LinearSVC(C=1.0, dual="auto", tol=1e-4, max_iter=20000, random_state=42),
        "rbf_svm": SVC(C=1.0, kernel="rbf", gamma="scale", tol=1e-3, random_state=42),
    }
    for name, estimator in classifiers.items():
        model = OneVsRestClassifier(estimator, n_jobs=1)
        start = perf_counter()
        model.fit(x_train, y_train)
        train_seconds = perf_counter() - start
        start = perf_counter()
        predictions = model.predict(x_val)
        evaluate_seconds = perf_counter() - start
        metrics = calculate_metrics(y_val, predictions, names)
        metrics.update(train_seconds=train_seconds, prediction_seconds=evaluate_seconds,
                       parameters=estimator.get_params(), predictions=predictions.tolist())
        results["models"][name] = metrics
        with (output / f"{name}.pkl").open("wb") as handle:
            pickle.dump({"classifier": model, "scaler": scaler, "class_to_label": mapping,
                         "feature_dim": x_train.shape[1], "source_dtype": str(dtype)}, handle)
        save_confusion_matrix(metrics["confusion_matrix"], names,
                              f"{name}: validation accuracy {metrics['accuracy']:.2%}",
                              output / f"{name}_confusion_matrix.png")
        print(f"{name}: accuracy={metrics['accuracy']:.6f} ({metrics['accuracy']:.2%})", flush=True)
    results["feature_files"] = {"train": train_paths, "val": val_paths}
    with (output / "results.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, allow_nan=False)
    print(f"Results saved to {output}", flush=True)


if __name__ == "__main__":
    main()

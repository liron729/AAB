"""Shared classification metrics and result visualizations."""

from pathlib import Path
import re
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


METRIC_COLUMNS = [
    "Algorithm",
    "Configuration",
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score",
]


def evaluate_predictions(
    model_id: str,
    algorithm: str,
    configuration: str,
    y_true: pd.Series,
    y_pred: Any,
    class_names: tuple[str, ...],
) -> dict[str, Any]:
    """Print a classification report and return metrics plus its confusion matrix."""
    metrics = {
        "model_id": model_id,
        "Algorithm": algorithm,
        "Configuration": configuration,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred, labels=class_names, average="weighted", zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, labels=class_names, average="weighted", zero_division=0
        ),
        "F1-score": f1_score(
            y_true, y_pred, labels=class_names, average="weighted", zero_division=0
        ),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=class_names
        ),
    }

    print("\n" + "-" * 78)
    print(f"TEST SET | {algorithm} | {configuration}")
    print("-" * 78)
    print(f"Accuracy:  {metrics['Accuracy']:.4f}")
    print(f"Precision: {metrics['Precision']:.4f} (weighted)")
    print(f"Recall:    {metrics['Recall']:.4f} (weighted)")
    print(f"F1-score:  {metrics['F1-score']:.4f} (weighted)")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=class_names,
            target_names=class_names,
            zero_division=0,
        )
    )
    return metrics


def plot_accuracy_comparison(results: pd.DataFrame, output_path: Path) -> None:
    """Save a bar chart comparing held-out accuracy across configurations."""
    ordered = results.sort_values("Accuracy", ascending=False)
    fig, axis = plt.subplots(figsize=(11, 6))
    sns.barplot(
        data=ordered,
        x="Accuracy",
        y="Configuration Label",
        hue="Configuration Label",
        palette="mako",
        legend=False,
        ax=axis,
    )
    axis.set(
        title="Test Accuracy Comparison",
        xlabel="Accuracy",
        ylabel="Algorithm configuration",
        xlim=(0, 1.05),
    )
    for container in axis.containers:
        axis.bar_label(container, fmt="%.3f", padding=3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_model_metrics_comparison(
    results: pd.DataFrame, output_path: Path
) -> None:
    """Save a grouped visual comparison of all weighted test metrics."""
    metric_names = {
        "Accuracy": "Accuracy",
        "Precision": "Weighted precision",
        "Recall": "Weighted recall",
        "F1-score": "Weighted F1",
    }
    comparison = results.melt(
        id_vars=["Configuration Label"],
        value_vars=list(metric_names),
        var_name="Metric",
        value_name="Score",
    )
    comparison["Metric"] = comparison["Metric"].map(metric_names)
    fig, axis = plt.subplots(figsize=(14, 7))
    sns.barplot(
        data=comparison,
        x="Configuration Label",
        y="Score",
        hue="Metric",
        palette="Set2",
        ax=axis,
    )
    axis.set(
        title="Test-Set Model Comparison (Weighted Metrics)",
        xlabel="Model configuration",
        ylabel="Score",
        ylim=(0, 1.05),
    )
    axis.tick_params(axis="x", labelrotation=35)
    for label in axis.get_xticklabels():
        label.set_horizontalalignment("right")
    axis.legend(title="Metric", loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_cross_validation_stability(
    results: pd.DataFrame, output_path: Path
) -> None:
    """Plot mean fold accuracy with one standard deviation as error bars."""
    ordered = results.sort_values("Mean Accuracy", ascending=True)
    fig, axis = plt.subplots(figsize=(10, 6))
    axis.errorbar(
        ordered["Mean Accuracy"],
        ordered["Configuration"],
        xerr=ordered["Std Accuracy"],
        fmt="o",
        capsize=4,
        color="#2878B5",
    )
    axis.set(
        title="Five-Fold Cross-Validation Stability (Training Split)",
        xlabel="Mean accuracy +/- one standard deviation",
        ylabel="Model configuration",
        xlim=(0, 1.05),
    )
    axis.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(
    evaluations: list[dict[str, Any]],
    class_names: tuple[str, ...],
    results_dir: Path,
) -> None:
    """Save one labeled heatmap for each evaluated model configuration."""
    for result in evaluations:
        fig, axis = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            result["confusion_matrix"],
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=axis,
        )
        axis.set(
            title=f"Confusion Matrix: {result['Algorithm']} ({result['Configuration']})",
            xlabel="Predicted class",
            ylabel="Actual class",
        )
        fig.tight_layout()
        filename = re.sub(r"[^a-z0-9]+", "_", result["model_id"].lower()).strip("_")
        fig.savefig(results_dir / f"confusion_matrix_{filename}.png", dpi=150)
        plt.close(fig)


def plot_one_r_errors(error_comparison: pd.DataFrame, output_path: Path) -> None:
    """Save training error counts for the OneR feature-selection step."""
    ordered = error_comparison.sort_values(
        ["Training Errors", "Feature"], ascending=[True, True]
    )
    fig, axis = plt.subplots(figsize=(8, 5))
    sns.barplot(
        data=ordered,
        x="Feature",
        y="Training Errors",
        hue="Feature",
        palette="crest",
        legend=False,
        ax=axis,
    )
    axis.set(title="OneR Training Errors by Feature", ylabel="Misclassified training rows")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

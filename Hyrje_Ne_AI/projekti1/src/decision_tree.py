"""Decision tree training and visualization."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree

from Hyrje_Ne_AI.projekti1.src.preprocessing import FEATURE_COLUMNS


def create_decision_tree(
    max_depth: int | None = 5, class_weight: str | None = None
) -> Pipeline:
    """Create an entropy tree; defaults preserve the original depth-five model."""
    return Pipeline(
        steps=[
            (
                "encoding",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
            (
                "classifier",
                DecisionTreeClassifier(
                    criterion="entropy",
                    max_depth=max_depth,
                    class_weight=class_weight,
                    random_state=42,
                ),
            ),
        ]
    )


def save_tree_visualization(model: Pipeline, output_path: Path) -> None:
    """Save a readable plot using one-hot feature names and class names."""
    encoder = model.named_steps["encoding"]
    classifier = model.named_steps["classifier"]
    feature_names = encoder.get_feature_names_out(FEATURE_COLUMNS)

    fig, axis = plt.subplots(figsize=(24, 12))
    plot_tree(
        classifier,
        feature_names=feature_names,
        class_names=classifier.classes_,
        filled=True,
        rounded=True,
        proportion=True,
        fontsize=8,
        ax=axis,
    )
    axis.set_title(
        f"Decision Tree (Entropy, Maximum Depth {classifier.max_depth})"
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_tree_feature_importance(
    model: Pipeline, csv_path: Path, plot_path: Path
) -> pd.DataFrame:
    """Aggregate one-hot split importance back to the six original features."""
    encoder = model.named_steps["encoding"]
    classifier = model.named_steps["classifier"]
    encoded_names = encoder.get_feature_names_out(FEATURE_COLUMNS)
    encoded_importance = pd.DataFrame(
        {
            "Encoded Feature": encoded_names,
            "Importance": classifier.feature_importances_,
        }
    )
    encoded_importance["Feature"] = encoded_importance["Encoded Feature"].map(
        lambda name: next(
            feature for feature in FEATURE_COLUMNS if name.startswith(f"{feature}_")
        )
    )
    importance = (
        encoded_importance.groupby("Feature", as_index=False)["Importance"]
        .sum()
        .sort_values("Importance", ascending=False, ignore_index=True)
    )
    importance.to_csv(csv_path, index=False, float_format="%.6f")

    fig, axis = plt.subplots(figsize=(8, 5))
    sns.barplot(
        data=importance,
        x="Importance",
        y="Feature",
        hue="Feature",
        palette="crest",
        legend=False,
        ax=axis,
    )
    axis.set(
        title="Decision Tree Feature Importance",
        xlabel="Total importance across one-hot categories",
        ylabel="Original feature",
        xlim=(0, 1),
    )
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return importance

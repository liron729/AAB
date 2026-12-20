"""Dataset summaries and exploratory distribution charts."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from Hyrje_Ne_AI.projekti1.src.preprocessing import CLASS_NAMES, FEATURE_COLUMNS, TARGET_COLUMN


def run_exploration(data: pd.DataFrame, results_dir: Path) -> None:
    """Print basic data-quality and class summaries, then save EDA charts."""
    results_dir.mkdir(parents=True, exist_ok=True)
    print("\n" + "=" * 78)
    print("01 | EXPLORATORY DATA ANALYSIS")
    print("=" * 78)
    print(
        f"Rows: {len(data):,} | Features: {len(FEATURE_COLUMNS)} | "
        f"Missing values: {int(data.isna().sum().sum())} | "
        f"Duplicate rows: {int(data.duplicated().sum())}"
    )
    class_counts = data[TARGET_COLUMN].value_counts().reindex(
        CLASS_NAMES, fill_value=0
    )
    class_summary = pd.DataFrame(
        {
            "Records": class_counts,
            "Share": (class_counts / len(data)).map(lambda share: f"{share:.1%}"),
        }
    )
    print("\nTarget class distribution:")
    print(class_summary.to_string())
    print("\nCategorical feature counts:")
    for feature in FEATURE_COLUMNS:
        counts = data[feature].value_counts().sort_index()
        print(f"  {feature:<10} " + " | ".join(f"{key}: {value}" for key, value in counts.items()))

    sns.set_theme(style="whitegrid")
    fig, axis = plt.subplots(figsize=(7, 5))
    sns.countplot(
        data=data,
        x=TARGET_COLUMN,
        order=CLASS_NAMES,
        hue=TARGET_COLUMN,
        palette="Set2",
        legend=False,
        ax=axis,
    )
    axis.set(title="Car Evaluation Class Distribution", xlabel="Class", ylabel="Records")
    fig.tight_layout()
    fig.savefig(results_dir / "class_distribution.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for axis, feature in zip(axes.flat, FEATURE_COLUMNS):
        order = sorted(data[feature].unique())
        sns.countplot(
            data=data,
            x=feature,
            order=order,
            hue=feature,
            palette="viridis",
            legend=False,
            ax=axis,
        )
        axis.set(title=feature.replace("_", " ").title(), xlabel=feature, ylabel="Records")
        axis.tick_params(axis="x", rotation=25)
    fig.suptitle("Input Feature Distributions", y=1.02)
    fig.tight_layout()
    fig.savefig(results_dir / "feature_distributions.png", dpi=150)
    plt.close(fig)

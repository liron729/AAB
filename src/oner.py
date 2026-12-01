"""A small, manual implementation of the OneR classification algorithm."""

from dataclasses import dataclass

import pandas as pd


@dataclass
class OneRModel:
    """OneR rules learned for the single feature with the fewest errors."""

    feature: str
    rules: dict[str, str]
    default_class: str
    training_errors: int

    def predict(self, features: pd.DataFrame) -> list[str]:
        """Apply the learned rules, using the training majority for unseen values."""
        predictions = features[self.feature].map(self.rules)
        return predictions.fillna(self.default_class).tolist()


def fit_one_r(
    X_train: pd.DataFrame, y_train: pd.Series
) -> tuple[OneRModel, pd.DataFrame]:
    """Evaluate every feature and return the lowest-error majority-value rules."""
    class_counts = y_train.value_counts().sort_index()
    default_class = str(class_counts.idxmax())
    feature_results: list[dict[str, object]] = []
    best_feature: str | None = None
    best_rules: dict[str, str] = {}
    best_errors = len(y_train) + 1

    for feature in X_train.columns:
        grouped = pd.DataFrame(
            {"value": X_train[feature], "target": y_train.to_numpy()}
        ).groupby("value", sort=True)["target"]
        rules: dict[str, str] = {}
        for value, classes in grouped:
            counts = classes.value_counts().sort_index()
            rules[str(value)] = str(counts.idxmax())

        predictions = X_train[feature].map(rules)
        errors = int(predictions.ne(y_train).sum())
        feature_results.append(
            {
                "Feature": feature,
                "Training Errors": errors,
                "Training Error Rate": errors / len(y_train),
                "Predicted Classes": ", ".join(sorted(set(rules.values()))),
                "Rules": "; ".join(
                    f"{value} -> {predicted_class}"
                    for value, predicted_class in sorted(rules.items())
                ),
            }
        )
        if errors < best_errors:
            best_feature = feature
            best_rules = rules
            best_errors = errors

    if best_feature is None:
        raise ValueError("OneR requires at least one input feature.")

    error_comparison = pd.DataFrame(feature_results).sort_values(
        ["Training Errors", "Feature"], ignore_index=True
    )
    return (
        OneRModel(
            feature=best_feature,
            rules=best_rules,
            default_class=default_class,
            training_errors=best_errors,
        ),
        error_comparison,
    )

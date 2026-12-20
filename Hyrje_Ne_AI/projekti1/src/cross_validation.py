"""Stratified cross-validation helpers for the project models."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate

from Hyrje_Ne_AI.projekti1.src.oner import fit_one_r


SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(
        precision_score, average="weighted", zero_division=0
    ),
    "recall": make_scorer(recall_score, average="weighted", zero_division=0),
    "f1": make_scorer(f1_score, average="weighted", zero_division=0),
}
METRIC_NAMES = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1-score",
}


def create_stratified_folds() -> StratifiedKFold:
    """Create reusable shuffled folds, keeping each class represented."""
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def _summarize_scores(
    configuration: str, scores: dict[str, list[float]]
) -> dict[str, object]:
    """Calculate a mean and sample standard deviation for each metric."""
    summary: dict[str, object] = {"Configuration": configuration}
    for metric, display_name in METRIC_NAMES.items():
        values = np.asarray(scores[metric], dtype=float)
        summary[f"Mean {display_name}"] = float(values.mean())
        summary[f"Std {display_name}"] = float(values.std(ddof=1))
    return summary


def cross_validate_estimators(
    estimators: dict[str, BaseEstimator],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    folds: StratifiedKFold,
) -> pd.DataFrame:
    """Evaluate sklearn pipelines on training-only folds."""
    summaries = []
    for configuration, estimator in estimators.items():
        fold_scores = cross_validate(
            estimator,
            X_train,
            y_train,
            cv=folds,
            scoring=SCORING,
            error_score="raise",
            n_jobs=1,
        )
        scores = {
            metric: fold_scores[f"test_{metric}"].tolist() for metric in SCORING
        }
        summaries.append(_summarize_scores(configuration, scores))
    return pd.DataFrame(summaries)


def cross_validate_one_r(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    folds: StratifiedKFold,
) -> pd.DataFrame:
    """Evaluate the manual OneR learner by refitting its rules in each fold."""
    fold_scores = {metric: [] for metric in SCORING}
    for training_indices, validation_indices in folds.split(X_train, y_train):
        fold_model, _ = fit_one_r(
            X_train.iloc[training_indices], y_train.iloc[training_indices]
        )
        actual = y_train.iloc[validation_indices]
        predicted = fold_model.predict(X_train.iloc[validation_indices])
        fold_scores["accuracy"].append(accuracy_score(actual, predicted))
        fold_scores["precision"].append(
            precision_score(actual, predicted, average="weighted", zero_division=0)
        )
        fold_scores["recall"].append(
            recall_score(actual, predicted, average="weighted", zero_division=0)
        )
        fold_scores["f1"].append(
            f1_score(actual, predicted, average="weighted", zero_division=0)
        )
    return pd.DataFrame([_summarize_scores("OneR", fold_scores)])

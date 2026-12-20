"""k-Nearest Neighbors experiments."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from Hyrje_Ne_AI.projekti1.src.preprocessing import FEATURE_COLUMNS


K_VALUES = (3, 5, 7)


def train_knn_models(
    X_train: pd.DataFrame, y_train: pd.Series
) -> dict[int, Pipeline]:
    """Fit one-hot encoded, scaled kNN models using training data only."""
    models: dict[int, Pipeline] = {}
    for k in K_VALUES:
        preprocessing = ColumnTransformer(
            transformers=[
                (
                    "categorical",
                    Pipeline(
                        steps=[
                            (
                                "one_hot",
                                OneHotEncoder(
                                    handle_unknown="ignore", sparse_output=False
                                ),
                            ),
                            ("scale", StandardScaler()),
                        ]
                    ),
                    list(FEATURE_COLUMNS),
                )
            ],
            remainder="drop",
        )
        model = Pipeline(
            steps=[
                ("preprocessing", preprocessing),
                ("classifier", KNeighborsClassifier(n_neighbors=k)),
            ]
        )
        model.fit(X_train, y_train)
        models[k] = model
    return models

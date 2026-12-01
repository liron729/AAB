"""Categorical Naive Bayes model construction."""

from sklearn.naive_bayes import CategoricalNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder


def create_naive_bayes_model() -> Pipeline:
    """Build a training-fitted ordinal encoder followed by CategoricalNB."""
    return Pipeline(
        steps=[
            ("encoding", OrdinalEncoder(dtype=int)),
            ("classifier", CategoricalNB()),
        ]
    )

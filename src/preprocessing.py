"""Dataset loading, validation, and leakage-safe train/test splitting."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "dataset" / "car.data"
FEATURE_COLUMNS = (
    "buying",
    "maint",
    "doors",
    "persons",
    "lug_boot",
    "safety",
)
TARGET_COLUMN = "class"
CLASS_NAMES = ("unacc", "acc", "good", "vgood")

VALID_VALUES = {
    "buying": {"vhigh", "high", "med", "low"},
    "maint": {"vhigh", "high", "med", "low"},
    "doors": {"2", "3", "4", "5more"},
    "persons": {"2", "4", "more"},
    "lug_boot": {"small", "med", "big"},
    "safety": {"low", "med", "high"},
    "class": set(CLASS_NAMES),
}


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the original headerless UCI file and validate its values."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Place the UCI car.data file there."
        )

    column_names = [*FEATURE_COLUMNS, TARGET_COLUMN]
    data = pd.read_csv(path, header=None, names=column_names, dtype=str)
    if data.shape[1] != len(column_names):
        raise ValueError(
            f"Expected {len(column_names)} columns in {path}, got {data.shape[1]}."
        )
    if data.empty:
        raise ValueError(f"Dataset at {path} is empty.")
    if data.isna().any().any() or data.eq("").any().any():
        raise ValueError(f"Dataset at {path} contains missing or blank values.")

    for column, valid_values in VALID_VALUES.items():
        invalid_values = set(data[column].unique()) - valid_values
        if invalid_values:
            raise ValueError(
                f"Unexpected values in '{column}': {sorted(invalid_values)}."
            )

    return data


def split_dataset(
    data: pd.DataFrame, test_size: float = 0.2, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create one stratified split shared by every experiment."""
    features = data.loc[:, FEATURE_COLUMNS]
    target = data[TARGET_COLUMN]
    return train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
        stratify=target,
    )

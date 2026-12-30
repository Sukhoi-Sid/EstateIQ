"""Load, validate, and summarize the official Kaggle competition CSV files."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

TARGET_COLUMN = "SalePrice"
TRAIN_FILENAME = "train.csv"
TEST_FILENAME = "test.csv"


def load_competition_data(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Kaggle train/test CSVs and check their expected target and features."""
    train_path = raw_dir / TRAIN_FILENAME
    test_path = raw_dir / TEST_FILENAME
    missing_paths = [path for path in (train_path, test_path) if not path.is_file()]
    if missing_paths:
        missing_list = "\n".join(f"  - {path}" for path in missing_paths)
        raise FileNotFoundError(
            "Required Kaggle competition file(s) are missing:\n"
            f"{missing_list}\n"
            "Download the competition ZIP from "
            "https://www.kaggle.com/competitions/"
            "house-prices-advanced-regression-techniques/data, "
            "extract train.csv and test.csv, and place both in data/raw/."
        )

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    if train.empty or test.empty:
        raise ValueError("Both Kaggle CSV files must contain at least one row.")
    if TARGET_COLUMN not in train.columns:
        raise ValueError(f"{TRAIN_FILENAME} must contain {TARGET_COLUMN!r}.")
    if TARGET_COLUMN in test.columns:
        raise ValueError(
            f"{TEST_FILENAME} must not contain the target column {TARGET_COLUMN!r}."
        )
    if not pd.api.types.is_numeric_dtype(train[TARGET_COLUMN]):
        raise ValueError(f"{TARGET_COLUMN!r} in {TRAIN_FILENAME} must be numeric.")
    if train[TARGET_COLUMN].isna().any():
        raise ValueError(f"{TARGET_COLUMN!r} in {TRAIN_FILENAME} contains missing values.")

    train_features = set(train.columns) - {TARGET_COLUMN}
    test_features = set(test.columns)
    if train_features != test_features:
        missing_from_test = sorted(train_features - test_features)
        missing_from_train = sorted(test_features - train_features)
        raise ValueError(
            "Training and test feature columns do not match. "
            f"Missing from {TEST_FILENAME}: {missing_from_test}; "
            f"missing from {TRAIN_FILENAME}: {missing_from_train}."
        )

    return train, test


def _print_table_summary(label: str, frame: pd.DataFrame) -> None:
    """Print the requested structural and data-quality details for one split."""
    print(f"\n{label}")
    print("-" * len(label))
    print(f"Rows: {len(frame):,}")
    print(f"Columns: {len(frame.columns):,}")
    print("Column names:")
    print(", ".join(str(column) for column in frame.columns))
    print("\nData types:")
    print(frame.dtypes.to_string())
    print("\nMissing values by column:")
    print(frame.isna().sum().to_string())
    print(f"\nDuplicate rows: {int(frame.duplicated().sum()):,}")


def inspect_competition_data(raw_dir: Path) -> None:
    """Validate both Kaggle files and display the requested dataset summary."""
    train, test = load_competition_data(raw_dir)
    _print_table_summary("Training data", train)
    _print_table_summary("Test data", test)
    print(f"\n{TARGET_COLUMN} statistics (training data)")
    print("-" * (len(TARGET_COLUMN) + len(" statistics (training data)")))
    print(train[TARGET_COLUMN].describe().to_string())

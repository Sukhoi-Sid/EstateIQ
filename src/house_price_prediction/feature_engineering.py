"""Leakage-safe, row-wise feature engineering for the Ames Housing schema."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

TARGET_COLUMN = "SalePrice"

STRUCTURAL_ABSENCE_CATEGORIES: tuple[str, ...] = (
    "Alley",
    "BsmtQual",
    "BsmtCond",
    "BsmtExposure",
    "BsmtFinType1",
    "BsmtFinType2",
    "FireplaceQu",
    "GarageType",
    "GarageFinish",
    "GarageQual",
    "GarageCond",
    "PoolQC",
    "Fence",
    "MiscFeature",
    "MasVnrType",
)

STRUCTURAL_NUMERIC_GROUPS: dict[str, tuple[str, ...]] = {
    "BsmtQual": (
        "BsmtFinSF1",
        "BsmtFinSF2",
        "BsmtUnfSF",
        "TotalBsmtSF",
        "BsmtFullBath",
        "BsmtHalfBath",
    ),
    "GarageType": ("GarageYrBlt", "GarageCars", "GarageArea"),
    "PoolQC": ("PoolArea",),
    "MasVnrType": ("MasVnrArea",),
}

ENGINEERED_FEATURE_INPUTS: dict[str, tuple[str, ...]] = {
    "TotalSF": ("GrLivArea", "TotalBsmtSF"),
    "TotalBathrooms": ("FullBath", "HalfBath", "BsmtFullBath", "BsmtHalfBath"),
    "TotalPorchSF": ("OpenPorchSF", "EnclosedPorch", "3SsnPorch", "ScreenPorch"),
    "HouseAge": ("YrSold", "YearBuilt"),
    "RemodeledAge": ("YrSold", "YearRemodAdd"),
}

DROPPED_SOURCE_COLUMNS: tuple[str, ...] = (
    "Id",
    "GrLivArea",
    "TotalBsmtSF",
    "FullBath",
    "HalfBath",
    "BsmtFullBath",
    "BsmtHalfBath",
    "OpenPorchSF",
    "EnclosedPorch",
    "3SsnPorch",
    "ScreenPorch",
    "YearBuilt",
    "YearRemodAdd",
)


def _is_absent_category(values: pd.Series) -> pd.Series:
    """Recognize empty and explicit Ames absence markers, not generic missingness."""
    text_values = values.astype("string").str.strip()
    return values.isna() | text_values.isin({"NA", "None"})


class AmesFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add useful Ames property aggregates without learning from validation data.

    Known structural-absence markers become the explicit ``"None"`` category.
    Other missing categorical information is left missing for the pipeline's
    separate ``"Missing"`` imputation category.
    """

    required_columns: ClassVar[tuple[str, ...]] = tuple(
        dict.fromkeys(
            column
            for columns in ENGINEERED_FEATURE_INPUTS.values()
            for column in columns
        )
    )

    def fit(self, X: pd.DataFrame, y: object = None) -> AmesFeatureEngineer:
        """Validate the Ames schema and record its input columns."""
        self._validate_frame(X)
        missing_columns = sorted(set(self.required_columns) - set(X.columns))
        if missing_columns:
            raise ValueError(
                "Ames feature engineering requires these columns: "
                f"{missing_columns}."
            )
        if TARGET_COLUMN in X.columns:
            raise ValueError(
                f"Remove {TARGET_COLUMN!r} from predictors before preprocessing."
            )
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = len(self.feature_names_in_)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Map structural absence, build aggregates, and remove redundant inputs."""
        check_is_fitted(self, "feature_names_in_")
        self._validate_frame(X)
        expected = list(self.feature_names_in_)
        if list(X.columns) != expected:
            raise ValueError(
                "Prediction data must have the same columns, in the same order, "
                "as the data used to fit the preprocessing pipeline."
            )

        features = X.copy()
        if TARGET_COLUMN in features.columns:
            raise ValueError(
                f"Remove {TARGET_COLUMN!r} from predictors before preprocessing."
            )

        for column in STRUCTURAL_ABSENCE_CATEGORIES:
            if column in features.columns:
                absent = _is_absent_category(features[column])
                features[column] = features[column].astype("object")
                features.loc[absent, column] = "None"

        for absence_column, numeric_columns in STRUCTURAL_NUMERIC_GROUPS.items():
            if absence_column not in features.columns:
                continue
            absent = features[absence_column].eq("None")
            for numeric_column in numeric_columns:
                if numeric_column in features.columns:
                    fill_rows = absent & features[numeric_column].isna()
                    features.loc[fill_rows, numeric_column] = 0

        if "MSSubClass" in features.columns:
            features["MSSubClass"] = features["MSSubClass"].astype("string")

        features["TotalSF"] = features["GrLivArea"] + features["TotalBsmtSF"]
        features["TotalBathrooms"] = (
            features["FullBath"]
            + 0.5 * features["HalfBath"]
            + features["BsmtFullBath"]
            + 0.5 * features["BsmtHalfBath"]
        )
        features["TotalPorchSF"] = features[
            list(ENGINEERED_FEATURE_INPUTS["TotalPorchSF"])
        ].sum(axis=1, min_count=len(ENGINEERED_FEATURE_INPUTS["TotalPorchSF"]))
        features["HouseAge"] = features["YrSold"] - features["YearBuilt"]
        features["RemodeledAge"] = features["YrSold"] - features["YearRemodAdd"]

        return features.drop(
            columns=[
                column
                for column in DROPPED_SOURCE_COLUMNS
                if column in features.columns
            ]
        )

    def get_feature_names_out(
        self, input_features: list[str] | np.ndarray | None = None
    ) -> np.ndarray:
        """Return names after aggregate inputs and the ID have been removed."""
        check_is_fitted(self, "feature_names_in_")
        if input_features is not None and list(input_features) != list(
            self.feature_names_in_
        ):
            raise ValueError("input_features must match the fitted input columns.")
        retained = [
            column
            for column in self.feature_names_in_
            if column not in DROPPED_SOURCE_COLUMNS
        ]
        return np.asarray(
            [*retained, *ENGINEERED_FEATURE_INPUTS.keys()], dtype=object
        )

    @staticmethod
    def _validate_frame(X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Ames preprocessing requires a pandas DataFrame.")
        if X.columns.has_duplicates:
            raise ValueError("Predictor column names must be unique.")

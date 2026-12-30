"""Reusable, train-fitted preprocessing pipelines for Ames price regression."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from .feature_engineering import AmesFeatureEngineer, TARGET_COLUMN

NON_LOG_NUMERIC_COLUMNS = frozenset(
    {"OverallQual", "OverallCond", "MoSold", "YrSold", "GarageYrBlt"}
)


class SkewedLogTransformer(BaseEstimator, TransformerMixin):
    """Apply log1p to nonnegative, skewed numeric features selected at fit time."""

    def __init__(self, skew_threshold: float = 1.0) -> None:
        self.skew_threshold = skew_threshold

    def fit(self, X: pd.DataFrame, y: object = None) -> SkewedLogTransformer:
        """Select columns using only the nonmissing values passed to fit."""
        self._validate_frame(X)
        if self.skew_threshold < 0:
            raise ValueError("skew_threshold must be nonnegative.")

        numeric_columns = X.select_dtypes(include=[np.number]).columns
        selected: list[str] = []
        for column in numeric_columns:
            values = X[column].dropna()
            if values.empty or (values < 0).any():
                continue
            skewness = values.skew()
            if pd.notna(skewness) and skewness > self.skew_threshold:
                if column not in NON_LOG_NUMERIC_COLUMNS:
                    selected.append(column)

        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.skewed_columns_ = tuple(selected)
        self.n_features_in_ = len(self.feature_names_in_)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Log-transform selected columns and preserve missing values for imputation."""
        check_is_fitted(self, "skewed_columns_")
        self._validate_frame(X)
        if list(X.columns) != list(self.feature_names_in_):
            raise ValueError(
                "Numeric columns must match the columns used to fit "
                "the skew transformer."
            )

        transformed = X.copy()
        for column in self.skewed_columns_:
            values = transformed[column]
            if (values.dropna() < 0).any():
                raise ValueError(
                    f"Cannot apply log1p to negative values in {column!r}."
                )
            transformed[column] = np.log1p(values)
        return transformed

    def get_feature_names_out(
        self, input_features: list[str] | np.ndarray | None = None
    ) -> np.ndarray:
        """Return the unchanged feature names."""
        check_is_fitted(self, "feature_names_in_")
        if input_features is not None and list(input_features) != list(
            self.feature_names_in_
        ):
            raise ValueError("input_features must match the fitted input columns.")
        return self.feature_names_in_.copy()

    @staticmethod
    def _validate_frame(X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("SkewedLogTransformer requires a pandas DataFrame.")


def split_target(
    frame: pd.DataFrame, target_column: str = TARGET_COLUMN
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate the numeric target from predictors before any preprocessing."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Training data must be a pandas DataFrame.")
    if target_column not in frame.columns:
        raise ValueError(f"Training data must contain {target_column!r}.")
    if frame.columns.has_duplicates:
        raise ValueError("Training data column names must be unique.")

    target = frame[target_column]
    if not pd.api.types.is_numeric_dtype(target):
        raise ValueError(f"{target_column!r} must be numeric.")
    if target.isna().any():
        raise ValueError(f"{target_column!r} contains missing values.")
    return frame.drop(columns=[target_column]).copy(), target.copy()


def build_preprocessor(skew_threshold: float = 1.0) -> Pipeline:
    """Build reusable Ames feature and column transformations.

    Fit this pipeline only on the training partition. Numeric medians, category
    vocabularies, scaling statistics, and skew selections are learned on fit;
    unknown categories at transform time are ignored safely.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("skewed_log", SkewedLogTransformer(skew_threshold=skew_threshold)),
            (
                "imputer",
                SimpleImputer(strategy="median", keep_empty_features=True),
            ),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value="Missing",
                    keep_empty_features=True,
                ),
            ),
            (
                "one_hot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    columns = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, make_column_selector(dtype_include=np.number)),
            (
                "categorical",
                categorical_pipeline,
                make_column_selector(
                    dtype_include=["object", "category", "string"]
                ),
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    return Pipeline(
        steps=[
            ("feature_engineering", AmesFeatureEngineer()),
            ("columns", columns),
        ]
    )


def _log1p_target(y: Any) -> np.ndarray:
    values = np.asarray(y, dtype=float)
    if not np.isfinite(values).all() or (values <= -1).any():
        raise ValueError("Targets must be finite and greater than -1 for log1p.")
    return np.log1p(values)


def _expm1_target(y: Any) -> np.ndarray:
    return np.expm1(np.asarray(y, dtype=float))


def build_regression_pipeline(
    estimator: Any, *, log_target: bool = True, skew_threshold: float = 1.0
) -> Any:
    """Pair preprocessing with an estimator and optional log-target inversion.

    When ``log_target`` is true, fitting models ``log1p(SalePrice)`` and
    ``predict`` returns values converted back with ``expm1``.
    """
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(skew_threshold=skew_threshold)),
            ("estimator", estimator),
        ]
    )
    if not log_target:
        return pipeline

    from sklearn.compose import TransformedTargetRegressor

    return TransformedTargetRegressor(
        regressor=pipeline,
        func=_log1p_target,
        inverse_func=_expm1_target,
        check_inverse=True,
    )

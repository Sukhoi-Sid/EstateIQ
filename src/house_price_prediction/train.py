"""Reproducible model comparison for the Ames Housing training data."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
    root_mean_squared_log_error,
)
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.tree import DecisionTreeRegressor

from .data import load_ames_housing
from .preprocessing import build_regression_pipeline, split_target

RANDOM_STATE = 42
VALIDATION_SIZE = 0.2
CV_FOLDS = 5
OPENML_ARFF_MD5 = "d5ca59f8d02b1b1c127034392c0f995f"

def _negative_rmsle_scorer(
    estimator: Any, X: pd.DataFrame, y: pd.Series
) -> float:
    return -_rmsle(y, estimator.predict(X))


SCORING = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
    "rmsle": _negative_rmsle_scorer,
}


def _rmsle(actual: Any, predicted: Any) -> float:
    """Compute RMSLE after clipping negative price estimates to zero."""
    clipped_predictions = np.maximum(np.asarray(predicted, dtype=float), 0.0)
    return float(root_mean_squared_log_error(actual, clipped_predictions))


def _load_training_frame(project_root: Path) -> tuple[pd.DataFrame, str]:
    """Load Kaggle train.csv, or the checksum-verified OpenML training mirror."""
    kaggle_train = project_root / "data" / "raw" / "train.csv"
    if kaggle_train.is_file():
        return pd.read_csv(kaggle_train), "Kaggle train.csv"

    openml_arff = project_root / "data" / "raw" / "house_prices.arff"
    if openml_arff.is_file():
        checksum = hashlib.md5(
            openml_arff.read_bytes(), usedforsecurity=False
        ).hexdigest()
        if checksum != OPENML_ARFF_MD5:
            raise ValueError(
                "The local OpenML ARFF file does not match the published "
                "checksum for dataset 42165; refusing to train on unverified data."
            )
        return (
            load_ames_housing(openml_arff),
            "OpenML 42165 checksum-verified Kaggle training mirror",
        )

    raise FileNotFoundError(
        "Training data is unavailable. Download the official Kaggle train.csv "
        "to data/raw/train.csv. The verified OpenML 42165 ARFF mirror can also "
        "be used if present at data/raw/house_prices.arff."
    )


def _build_estimators() -> dict[str, RegressorMixin]:
    """Return fixed, reproducible model configurations for fair comparison."""
    estimators: dict[str, RegressorMixin] = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=10.0),
        "Lasso Regression": Lasso(alpha=0.0005, max_iter=20_000),
        "ElasticNet": ElasticNet(alpha=0.0005, l1_ratio=0.5, max_iter=20_000),
        "Decision Tree": DecisionTreeRegressor(
            min_samples_leaf=2, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=1,
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=2,
            random_state=RANDOM_STATE,
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.05,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        ),
    }

    if importlib.util.find_spec("xgboost") is None:
        print("Skipping XGBoost: it is not installed in the active environment.")
    else:
        try:
            xgb_regressor = importlib.import_module("xgboost").XGBRegressor
        except (ImportError, OSError) as error:
            print(f"Skipping XGBoost: installed package is not usable ({error}).")
        else:
            estimators["XGBoost"] = xgb_regressor(
                n_estimators=300,
                learning_rate=0.04,
                max_depth=3,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="reg:squarederror",
                random_state=RANDOM_STATE,
                n_jobs=1,
                verbosity=0,
            )
    return estimators


def _price_metrics(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    """Calculate regression metrics in the original SalePrice units."""
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(root_mean_squared_error(actual, predicted)),
        "r2": float(r2_score(actual, predicted)),
        "rmsle": _rmsle(actual, predicted),
    }


def _save_comparison_plot(results: pd.DataFrame, figure_path: Path) -> None:
    """Plot cross-validation and holdout RMSE from the measured results."""
    ordered = results.sort_values("validation_rmse", ascending=True)
    positions = np.arange(len(ordered))
    height = 0.38

    figure, axis = plt.subplots(figsize=(11, max(5, len(ordered) * 0.65)))
    axis.barh(
        positions - height / 2,
        ordered["cv_rmse_mean"],
        height,
        label=f"{CV_FOLDS}-fold CV RMSE",
        color="#4472C4",
    )
    axis.barh(
        positions + height / 2,
        ordered["validation_rmse"],
        height,
        label="Holdout validation RMSE",
        color="#ED7D31",
    )
    axis.set_yticks(positions, ordered["model"])
    axis.invert_yaxis()
    axis.set_xlabel("RMSE (SalePrice units; lower is better)")
    axis.set_title("Regression Model Comparison")
    axis.legend()
    axis.grid(axis="x", linestyle=":", alpha=0.45)
    figure.tight_layout()
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(figure_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def run_training(project_root: Path) -> pd.DataFrame:
    """Run the common split/CV comparison, save fitted models, and verify reloads."""
    project_root = project_root.resolve()
    frame, data_source = _load_training_frame(project_root)
    X, y = split_target(frame)
    if (y < 0).any():
        raise ValueError("SalePrice must be nonnegative to report RMSLE.")
    if len(frame) <= CV_FOLDS:
        raise ValueError(
            f"At least {CV_FOLDS + 1} rows are required for {CV_FOLDS}-fold CV."
        )

    X_train, X_validation, y_train, y_validation = train_test_split(
        X,
        y,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
    )
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    estimators = _build_estimators()
    models_directory = project_root / "models"
    models_directory.mkdir(parents=True, exist_ok=True)
    fitted_models: dict[str, Any] = {}
    records: list[dict[str, Any]] = []

    print(
        f"Source: {data_source}; rows: {len(frame):,}; "
        f"features: {X.shape[1]:,}; holdout rows: {len(X_validation):,}"
    )
    print(
        f"Evaluation: {CV_FOLDS}-fold shuffled CV on training partition; "
        f"{VALIDATION_SIZE:.0%} holdout; seed={RANDOM_STATE}"
    )

    for model_name, estimator in estimators.items():
        print(f"Evaluating {model_name}...")
        model = build_regression_pipeline(estimator, log_target=True)
        cv_result = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring=SCORING,
            return_train_score=True,
            n_jobs=1,
            error_score="raise",
        )

        final_fit_started = time.perf_counter()
        model.fit(X_train, y_train)
        final_fit_seconds = time.perf_counter() - final_fit_started
        train_predictions = model.predict(X_train)
        validation_predictions = model.predict(X_validation)
        train_metrics = _price_metrics(y_train, train_predictions)
        validation_metrics = _price_metrics(y_validation, validation_predictions)

        model_filename = f"{model_name.lower().replace(' ', '_')}.joblib"
        model_path = models_directory / model_filename
        joblib.dump(model, model_path)
        reloaded_model = joblib.load(model_path)
        expected_predictions = model.predict(X_validation.iloc[:3])
        loaded_predictions = reloaded_model.predict(X_validation.iloc[:3])
        if not np.allclose(
            expected_predictions, loaded_predictions, rtol=1e-8, atol=1e-8
        ):
            raise RuntimeError(
                f"Reloaded artifact predictions differ for {model_name}."
            )
        fitted_models[model_name] = reloaded_model

        records.append(
            {
                "model": model_name,
                "data_source": data_source,
                "sample_count": len(frame),
                "random_state": RANDOM_STATE,
                "cv_folds": CV_FOLDS,
                "validation_fraction": VALIDATION_SIZE,
                "cv_fit_seconds_mean": float(np.mean(cv_result["fit_time"])),
                "final_fit_seconds": final_fit_seconds,
                "cv_train_rmse_mean": float(
                    -np.mean(cv_result["train_rmse"])
                ),
                "cv_rmse_mean": float(-np.mean(cv_result["test_rmse"])),
                "cv_rmse_std": float(np.std(cv_result["test_rmse"], ddof=1)),
                "cv_mae_mean": float(-np.mean(cv_result["test_mae"])),
                "cv_mae_std": float(np.std(cv_result["test_mae"], ddof=1)),
                "cv_r2_mean": float(np.mean(cv_result["test_r2"])),
                "cv_r2_std": float(np.std(cv_result["test_r2"], ddof=1)),
                "cv_rmsle_mean": float(-np.mean(cv_result["test_rmsle"])),
                "cv_rmsle_std": float(np.std(cv_result["test_rmsle"], ddof=1)),
                "train_mae": train_metrics["mae"],
                "train_rmse": train_metrics["rmse"],
                "train_r2": train_metrics["r2"],
                "train_rmsle": train_metrics["rmsle"],
                "validation_mae": validation_metrics["mae"],
                "validation_rmse": validation_metrics["rmse"],
                "validation_r2": validation_metrics["r2"],
                "validation_rmsle": validation_metrics["rmsle"],
                "validation_train_rmse_gap": (
                    validation_metrics["rmse"] - train_metrics["rmse"]
                ),
                "artifact": str(Path("models") / model_filename),
            }
        )
        print(
            f"  CV RMSE={-np.mean(cv_result['test_rmse']):,.2f}; "
            f"validation RMSE={validation_metrics['rmse']:,.2f}; "
            f"validation MAE={validation_metrics['mae']:,.2f}; "
            f"validation R2={validation_metrics['r2']:.4f}"
        )

    results = pd.DataFrame(records).sort_values(
        "validation_rmse", ascending=True
    ).reset_index(drop=True)
    results.insert(0, "selected_by_validation_rmse", False)
    results.loc[0, "selected_by_validation_rmse"] = True

    best_model_name = str(results.loc[0, "model"])
    best_model_path = models_directory / "best_model.joblib"
    joblib.dump(fitted_models[best_model_name], best_model_path)
    loaded_best_model = joblib.load(best_model_path)
    best_predictions = loaded_best_model.predict(X_validation.iloc[:1])
    if best_predictions.shape != (1,) or not np.isfinite(best_predictions).all():
        raise RuntimeError("The reloaded best model failed its prediction check.")

    results_directory = project_root / "reports" / "results"
    results_directory.mkdir(parents=True, exist_ok=True)
    results_path = results_directory / "model_comparison.csv"
    results.to_csv(results_path, index=False)
    figure_path = project_root / "reports" / "figures" / "model_comparison.png"
    _save_comparison_plot(results, figure_path)

    print(f"\nSelected by holdout validation RMSE: {best_model_name}")
    print(f"Model results: {results_path}")
    print(f"Comparison plot: {figure_path}")
    print(f"Verified best model reload: {best_model_path}")
    return results


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point for model comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Project root directory (defaults to the repository root).",
    )
    arguments = parser.parse_args(argv)
    try:
        run_training(arguments.project_root)
    except (FileNotFoundError, ValueError, ImportError) as error:
        print(f"Training could not complete: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

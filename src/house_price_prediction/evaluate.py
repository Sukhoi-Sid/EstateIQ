"""Tune promising regressors and produce honest cross-validated diagnostics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
    root_mean_squared_log_error,
)
from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV,
    cross_val_predict,
    cross_validate,
)

from .preprocessing import build_regression_pipeline, split_target
from .train import RANDOM_STATE, _build_estimators, _load_training_frame

TUNING_CV_FOLDS = 3
SEARCH_ITERATIONS = 5
PERMUTATION_REPEATS = 5
FINAL_HOLDOUT_REASON = (
    "All 1,460 available labeled rows participated in Phase 4 model fitting, "
    "cross-validation, or validation-based model selection. No untouched "
    "labeled holdout remains. Kaggle test.csv has no SalePrice labels and was "
    "not used. A genuinely independent labeled dataset is required for final "
    "holdout metrics."
)


def _unavailable_final_holdout_report(reason: str) -> dict[str, Any]:
    return {"status": "unavailable", "metrics": None, "reason": reason}


def _regression_metrics(
    actual: pd.Series | np.ndarray, predicted: np.ndarray
) -> dict[str, float]:
    """Return regression metrics in the original SalePrice scale."""
    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(predicted, dtype=float)
    nonnegative_predictions = np.maximum(predicted_values, 0.0)
    return {
        "mae": float(mean_absolute_error(actual_values, predicted_values)),
        "rmse": float(root_mean_squared_error(actual_values, predicted_values)),
        "r2": float(r2_score(actual_values, predicted_values)),
        "rmsle": float(
            root_mean_squared_log_error(actual_values, nonnegative_predictions)
        ),
    }


def _candidate_searches() -> dict[str, tuple[Any, dict[str, Any]]]:
    """Define candidates chosen from measured Phase 4 validation/CV results."""
    return {
        "ElasticNet": (
            ElasticNet(max_iter=30_000),
            {
                "regressor__estimator__alpha": loguniform(1e-5, 0.1),
                "regressor__estimator__l1_ratio": uniform(0.05, 0.95),
            },
        ),
        "Lasso Regression": (
            Lasso(max_iter=30_000),
            {"regressor__estimator__alpha": loguniform(1e-5, 0.1)},
        ),
        "Ridge Regression": (
            Ridge(),
            {"regressor__estimator__alpha": loguniform(0.01, 1_000.0)},
        ),
        "Gradient Boosting": (
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            {
                "regressor__estimator__n_estimators": randint(100, 401),
                "regressor__estimator__learning_rate": loguniform(0.02, 0.15),
                "regressor__estimator__max_depth": [1, 2, 3],
                "regressor__estimator__min_samples_leaf": randint(1, 11),
                "regressor__estimator__subsample": uniform(0.7, 0.3),
            },
        ),
        "HistGradientBoosting": (
            HistGradientBoostingRegressor(random_state=RANDOM_STATE),
            {
                "regressor__estimator__max_iter": randint(100, 401),
                "regressor__estimator__learning_rate": loguniform(0.02, 0.15),
                "regressor__estimator__max_leaf_nodes": [15, 31, 63],
                "regressor__estimator__min_samples_leaf": randint(10, 31),
                "regressor__estimator__l2_regularization": loguniform(1e-3, 10.0),
            },
        ),
        "Random Forest": (
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1),
            {
                "regressor__estimator__n_estimators": randint(100, 401),
                "regressor__estimator__max_depth": [None, 10, 20, 30],
                "regressor__estimator__min_samples_leaf": randint(1, 6),
                "regressor__estimator__max_features": ["sqrt", 0.7, 1.0],
            },
        ),
    }


def _phase4_baselines(project_root: Path) -> pd.DataFrame:
    """Load prior measured results used to motivate tuning candidates."""
    path = project_root / "reports" / "results" / "model_comparison.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"Phase 4 comparison results are required to select candidates: {path}"
        )
    results = pd.read_csv(path)
    required = {"model", "cv_rmse_mean", "validation_rmse"}
    if not required.issubset(results.columns):
        raise ValueError(f"{path} is missing expected Phase 4 metric columns.")
    return results


def _systematic_error_summary(
    actual: pd.Series, predicted: np.ndarray
) -> dict[str, Any]:
    """Summarize signed error and its pattern across actual-price quintiles."""
    actual_values = np.asarray(actual, dtype=float)
    residuals = actual_values - np.asarray(predicted, dtype=float)
    price_groups = pd.qcut(
        actual_values, q=5, labels=False, duplicates="drop"
    )
    grouped = pd.DataFrame(
        {
            "price_quintile": price_groups,
            "actual": actual_values,
            "predicted": predicted,
            "residual": residuals,
        }
    ).groupby("price_quintile", observed=True)
    by_price_band = grouped.agg(
        count=("residual", "size"),
        actual_mean=("actual", "mean"),
        predicted_mean=("predicted", "mean"),
        mean_actual_minus_predicted=("residual", "mean"),
        mean_absolute_error=("residual", lambda values: values.abs().mean()),
    )
    return {
        "residual_definition": "actual SalePrice minus out-of-fold prediction",
        "mean_residual": float(np.mean(residuals)),
        "median_residual": float(np.median(residuals)),
        "underprediction_fraction": float(np.mean(residuals > 0)),
        "residual_quantiles": {
            str(q): float(np.quantile(residuals, q))
            for q in (0.05, 0.25, 0.5, 0.75, 0.95)
        },
        "by_actual_price_quintile": [
            {
                key: (int(value) if key == "count" else float(value))
                for key, value in row.items()
            }
            | {"price_quintile": int(quintile) + 1}
            for quintile, row in by_price_band.iterrows()
        ],
    }


def _save_diagnostic_plots(
    figure_directory: Path,
    actual: pd.Series,
    predicted: np.ndarray,
    importance: pd.DataFrame,
) -> None:
    """Save actual/prediction and error plots from CV out-of-fold predictions."""
    figure_directory.mkdir(parents=True, exist_ok=True)
    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(predicted, dtype=float)
    residuals = actual_values - predicted_values
    absolute_errors = np.abs(residuals)

    figure, axis = plt.subplots(figsize=(7, 6))
    axis.scatter(actual_values, predicted_values, alpha=0.55, s=22)
    limits = [
        min(actual_values.min(), predicted_values.min()),
        max(actual_values.max(), predicted_values.max()),
    ]
    axis.plot(limits, limits, color="black", linestyle="--", label="Ideal")
    axis.set(
        xlabel="Actual SalePrice",
        ylabel="Out-of-fold predicted SalePrice",
        title="Actual vs Predicted (CV Diagnostics)",
    )
    axis.legend()
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(
        figure_directory / "actual_vs_predicted.png", dpi=180, bbox_inches="tight"
    )
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 5))
    axis.hist(residuals, bins=40, color="#4472C4", alpha=0.85)
    axis.axvline(0, color="black", linestyle="--")
    axis.set(
        xlabel="Residual: actual minus predicted SalePrice",
        ylabel="Number of homes",
        title="Residual Distribution (CV Diagnostics)",
    )
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(
        figure_directory / "residual_distribution.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 5))
    axis.scatter(predicted_values, residuals, alpha=0.55, s=22)
    axis.axhline(0, color="black", linestyle="--")
    axis.set(
        xlabel="Out-of-fold predicted SalePrice",
        ylabel="Residual: actual minus predicted",
        title="Residuals vs Predicted (CV Diagnostics)",
    )
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(
        figure_directory / "residuals_vs_predicted.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)

    top_importance = importance.nlargest(20, "importance_mean").sort_values(
        "importance_mean"
    )
    figure, axis = plt.subplots(figsize=(9, max(6, len(top_importance) * 0.32)))
    axis.barh(
        top_importance["feature"],
        top_importance["importance_mean"],
        xerr=top_importance["importance_std"],
        color="#70AD47",
        alpha=0.9,
    )
    axis.set(
        xlabel="Decrease in training-set CV scoring value when permuted",
        title="Top Feature Permutation Importance (In-Sample; Descriptive)",
    )
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(
        figure_directory / "feature_importance.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 5))
    axis.hist(absolute_errors, bins=40, color="#ED7D31", alpha=0.85)
    axis.axvline(
        np.median(absolute_errors),
        color="black",
        linestyle="--",
        label=f"Median absolute error: {np.median(absolute_errors):,.0f}",
    )
    axis.set(
        xlabel="Absolute prediction error (SalePrice units)",
        ylabel="Number of homes",
        title="Absolute Error Distribution (CV Diagnostics)",
    )
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(
        figure_directory / "error_distribution.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)


def _json_value(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__} to JSON.")


def run_evaluation(project_root: Path) -> dict[str, Any]:
    """Tune candidates, save CV diagnostics, and mark final holdout unavailable."""
    project_root = project_root.resolve()
    frame, data_source = _load_training_frame(project_root)
    X, y = split_target(frame)
    if (y < 0).any():
        raise ValueError("SalePrice must be nonnegative to report RMSLE.")

    baseline_results = _phase4_baselines(project_root)
    candidates = _candidate_searches()
    missing_baselines = sorted(set(candidates) - set(baseline_results["model"]))
    if missing_baselines:
        raise ValueError(
            "Phase 4 results do not contain the selected tuning candidates: "
            f"{missing_baselines}."
        )

    cv = KFold(
        n_splits=TUNING_CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    phase4_estimators = _build_estimators()
    baseline_cv_results: dict[str, dict[str, float]] = {}
    for candidate_name in candidates:
        print(f"Scoring {candidate_name} baseline on the tuning CV folds...")
        scores = cross_validate(
            build_regression_pipeline(
                phase4_estimators[candidate_name], log_target=True
            ),
            X,
            y,
            cv=cv,
            scoring="neg_root_mean_squared_error",
            return_train_score=True,
            n_jobs=1,
            error_score="raise",
        )
        baseline_cv_results[candidate_name] = {
            "rmse_mean": float(-np.mean(scores["test_score"])),
            "rmse_std": float(np.std(scores["test_score"], ddof=1)),
            "train_rmse_mean": float(-np.mean(scores["train_score"])),
        }

    search_records: list[dict[str, Any]] = []
    searches: dict[str, RandomizedSearchCV] = {}

    for candidate_name, (estimator, parameter_distributions) in candidates.items():
        print(f"Tuning {candidate_name} ({SEARCH_ITERATIONS} randomized settings)...")
        search = RandomizedSearchCV(
            estimator=build_regression_pipeline(estimator, log_target=True),
            param_distributions=parameter_distributions,
            n_iter=SEARCH_ITERATIONS,
            scoring="neg_root_mean_squared_error",
            cv=cv,
            refit=True,
            return_train_score=True,
            random_state=RANDOM_STATE,
            n_jobs=1,
            error_score="raise",
        )
        search.fit(X, y)
        searches[candidate_name] = search
        best_index = int(search.best_index_)
        baseline = baseline_results.loc[
            baseline_results["model"] == candidate_name
        ].iloc[0]
        search_records.append(
            {
                "model": candidate_name,
                "phase4_validation_rmse": float(baseline["validation_rmse"]),
                "phase4_cv_rmse_mean": float(baseline["cv_rmse_mean"]),
                "tuning_cv_folds": TUNING_CV_FOLDS,
                "search_iterations": SEARCH_ITERATIONS,
                "baseline_cv_rmse_mean": baseline_cv_results[candidate_name][
                    "rmse_mean"
                ],
                "baseline_cv_rmse_std": baseline_cv_results[candidate_name][
                    "rmse_std"
                ],
                "baseline_cv_train_rmse_mean": baseline_cv_results[
                    candidate_name
                ]["train_rmse_mean"],
                "best_tuned_cv_rmse": float(-search.best_score_),
                "best_tuned_cv_rmse_std": float(
                    search.cv_results_["std_test_score"][best_index]
                ),
                "best_tuned_cv_train_rmse": float(
                    -search.cv_results_["mean_train_score"][best_index]
                ),
                "best_tuned_cv_rmse_gap": float(
                    -search.best_score_
                    + search.cv_results_["mean_train_score"][best_index]
                ),
                "best_parameters": json.dumps(search.best_params_, default=_json_value),
            }
        )

    search_results = pd.DataFrame(search_records).sort_values(
        "best_tuned_cv_rmse", ascending=True
    ).reset_index(drop=True)
    selected_name = str(search_results.loc[0, "model"])
    selected_search = searches[selected_name]
    selected_model = selected_search.best_estimator_

    print(f"Selected by {TUNING_CV_FOLDS}-fold tuning CV RMSE: {selected_name}")
    print("Generating cross-validated out-of-fold diagnostic predictions...")
    out_of_fold_predictions = cross_val_predict(
        selected_model,
        X,
        y,
        cv=cv,
        n_jobs=1,
        method="predict",
    )
    cv_metrics = _regression_metrics(y, out_of_fold_predictions)
    error_summary = _systematic_error_summary(y, out_of_fold_predictions)

    print("Calculating descriptive training-set permutation importance...")
    permutation = permutation_importance(
        selected_model,
        X,
        y,
        scoring="neg_root_mean_squared_error",
        n_repeats=PERMUTATION_REPEATS,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    importance = pd.DataFrame(
        {
            "feature": X.columns,
            "importance_mean": permutation.importances_mean,
            "importance_std": permutation.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)

    models_directory = project_root / "models"
    models_directory.mkdir(parents=True, exist_ok=True)
    artifact_path = models_directory / "tuned_best_model.joblib"
    joblib.dump(selected_model, artifact_path)
    loaded_model = joblib.load(artifact_path)
    test_predictions = loaded_model.predict(X.iloc[:3])
    if test_predictions.shape != (3,) or not np.isfinite(test_predictions).all():
        raise RuntimeError("Reloaded tuned model failed its prediction check.")

    results_directory = project_root / "reports" / "results"
    figures_directory = project_root / "reports" / "figures"
    results_directory.mkdir(parents=True, exist_ok=True)
    search_path = results_directory / "hyperparameter_search.csv"
    importance_path = results_directory / "feature_importance.csv"
    report_path = results_directory / "final_evaluation.json"
    search_results.to_csv(search_path, index=False)
    importance.to_csv(importance_path, index=False)
    _save_diagnostic_plots(
        figures_directory, y, out_of_fold_predictions, importance
    )

    report: dict[str, Any] = {
        "dataset": {
            "source": data_source,
            "rows": int(len(frame)),
            "predictor_count": int(X.shape[1]),
            "target": "SalePrice",
            "kaggle_test_csv_used": False,
        },
        "model_selection": {
            "candidates": list(candidates),
            "selected_model": selected_name,
            "selection_metric": f"lowest mean {TUNING_CV_FOLDS}-fold CV RMSE",
            "best_parameters": selected_search.best_params_,
            "hyperparameter_search_iterations_per_model": SEARCH_ITERATIONS,
            "reproducible_random_state": RANDOM_STATE,
        },
        "tuned_cross_validation": {
            "folds": TUNING_CV_FOLDS,
            "metrics_on_out_of_fold_predictions": cv_metrics,
            "status": "development estimate; not a final holdout score",
            "selection_bias_note": (
                "Candidate and parameter selection used the same labeled dataset "
                "and CV protocol. These OOF diagnostics are exploratory and may "
                "be optimistic; they are not an untouched final test."
            ),
        },
        "baseline_comparison": {
            "model": selected_name,
            "phase4_holdout_rmse": float(
                baseline_results.loc[
                    baseline_results["model"] == selected_name,
                    "validation_rmse",
                ].iloc[0]
            ),
            "phase4_cv_rmse_mean": float(
                baseline_results.loc[
                    baseline_results["model"] == selected_name,
                    "cv_rmse_mean",
                ].iloc[0]
            ),
            "phase5_baseline_same_cv": baseline_cv_results[selected_name],
            "phase5_tuned_search_cv_rmse_mean": float(
                -selected_search.best_score_
            ),
            "phase5_tuned_search_cv_rmse_std": float(
                selected_search.cv_results_["std_test_score"][
                    selected_search.best_index_
                ]
            ),
            "comparison_note": (
                "The Phase 5 baseline and tuned CV use the same three folds. "
                "Phase 4 scores use a different split/fold design and are "
                "included only as historical context."
            ),
        },
        "final_holdout_evaluation": {
            **_unavailable_final_holdout_report(FINAL_HOLDOUT_REASON)
        },
        "systematic_error_analysis": error_summary,
        "feature_importance": {
            "method": "permutation importance with negative RMSE scoring",
            "computed_on": (
                "all labeled training rows used to refit the selected model"
            ),
            "interpretation": (
                "In-sample descriptive importance only; not an independent "
                "holdout analysis."
            ),
            "top_features": importance.head(10).to_dict(orient="records"),
        },
        "artifacts": {
            "selected_model": str(artifact_path.relative_to(project_root)),
            "hyperparameter_search": str(search_path.relative_to(project_root)),
            "feature_importance": str(importance_path.relative_to(project_root)),
            "figures_directory": str(figures_directory.relative_to(project_root)),
        },
    }
    report_path.write_text(
        json.dumps(report, indent=2, default=_json_value, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print(f"Selected tuned model: {selected_name}")
    print(f"OOF diagnostic metrics (not final test): {cv_metrics}")
    print(f"Final holdout: unavailable - {FINAL_HOLDOUT_REASON}")
    print(f"Evaluation report: {report_path}")
    print(f"Feature importance: {importance_path}")
    print(f"Verified selected artifact reload: {artifact_path}")
    return report


def main(argv: list[str] | None = None) -> int:
    """Run hyperparameter tuning and save the evaluation report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Project root directory (defaults to the repository root).",
    )
    arguments = parser.parse_args(argv)
    try:
        run_evaluation(arguments.project_root)
    except (FileNotFoundError, ImportError, ValueError) as error:
        print(f"Evaluation could not complete: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

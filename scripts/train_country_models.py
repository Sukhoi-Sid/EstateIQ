"""Train independent, leakage-free regression models for each available country.

Preserves the existing US Ames Housing model untouched. For each newly
supported country (SG, FR, GB, AU, IN, AE), this script:
  1. Loads its genuine downloaded dataset under data/raw/countries/<CODE>/
  2. Applies country-specific cleaning & target normalization
  3. Splits into 70% train / 15% validation / 15% untouched test (seed=42)
  4. Fits independent preprocessing pipelines strictly on the train split
  5. Compares multiple regression algorithms on the validation split
  6. Evaluates the winning pipeline once on the untouched test split
  7. Computes quintile bias, residual quantiles, and permutation importance
  8. Saves models/countries/<CODE>/best_model.joblib and
     reports/results/countries/<CODE>/evaluation.json
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from house_price_prediction.country_registry import (  # noqa: E402
    COUNTRIES_DATA_DIR,
    COUNTRIES_MODELS_DIR,
    COUNTRIES_RESULTS_DIR,
    COUNTRY_CONFIGS,
    ORDERED_COUNTRY_CODES,
)

RANDOM_STATE = 42
UNKNOWN_CATEGORY = "Other / not listed"
MANIFEST_PATH = COUNTRIES_DATA_DIR / "manifest.json"


def _parse_sqft(value: object) -> float:
    if pd.isna(value):
        return float("nan")
    text = str(value).strip()
    if "-" in text:
        parts = text.split("-")
        try:
            nums = [float(p.strip()) for p in parts[:2]]
            return float(np.mean(nums))
        except ValueError:
            return float("nan")
    match = re.match(r"^(\d+(?:\.\d+)?)\s*$", text)
    if match:
        return float(match.group(1))
    # Skip mixed non-sqft units (e.g., Sq. Meter, Acres, Guntha) instead of guessing.
    return float("nan")


def _parse_bhk(value: object) -> float:
    if pd.isna(value):
        return float("nan")
    match = re.match(r"^\s*(\d+)", str(value))
    return float(match.group(1)) if match else float("nan")


def _parse_storey_midpoint(value: object) -> float:
    if pd.isna(value):
        return float("nan")
    nums = re.findall(r"\d+", str(value))
    if len(nums) >= 2:
        return (float(nums[0]) + float(nums[1])) / 2.0
    if len(nums) == 1:
        return float(nums[0])
    return float("nan")


def _extract_uk_postcode_area(value: object) -> str:
    if pd.isna(value):
        return UNKNOWN_CATEGORY
    text = str(value).strip().upper()
    match = re.match(r"^([A-Z]{1,2})\d", text)
    return match.group(1) if match else UNKNOWN_CATEGORY


def _top_categories(series: pd.Series, max_count: int = 120, min_freq: int = 10) -> list[str]:
    counts = series.dropna().astype(str).value_counts()
    kept = counts[counts >= min_freq].head(max_count).index.tolist()
    return sorted(kept)


def _collapse_rare(series: pd.Series, allowed: set[str]) -> pd.Series:
    return series.astype(str).where(series.astype(str).isin(allowed), UNKNOWN_CATEGORY)


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    rmsle = float(
        np.sqrt(
            mean_squared_error(
                np.log1p(np.clip(y_true, 0.0, None)),
                np.log1p(np.clip(y_pred, 0.0, None)),
            )
        )
    )
    return {"mae": mae, "rmse": rmse, "r2": r2, "rmsle": rmsle}


def _diagnostics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    frame = pd.DataFrame({"actual": y_true, "predicted": y_pred})
    frame["residual"] = frame["actual"] - frame["predicted"]
    frame["abs_error"] = frame["residual"].abs()
    try:
        frame["price_quintile"] = pd.qcut(
            frame["actual"], q=5, labels=[1, 2, 3, 4, 5], duplicates="drop"
        ).astype(int)
    except ValueError:
        frame["price_quintile"] = 1

    quintiles = []
    for q, group in frame.groupby("price_quintile", sort=True):
        quintiles.append(
            {
                "price_quintile": int(q),
                "count": int(len(group)),
                "actual_mean": float(group["actual"].mean()),
                "predicted_mean": float(group["predicted"].mean()),
                "mean_actual_minus_predicted": float(group["residual"].mean()),
                "mean_absolute_error": float(group["abs_error"].mean()),
            }
        )

    quantiles = []
    for p in (0.05, 0.25, 0.5, 0.75, 0.95):
        quantiles.append(
            {"percentile": p, "residual": float(frame["residual"].quantile(p))}
        )

    return {
        "source": "Untouched 15% test-set diagnostics (held out from training and model selection).",
        "actual_vs_predicted_by_quintile": quintiles,
        "residual_summary": {
            "definition": "actual price minus predicted price",
            "mean": float(frame["residual"].mean()),
            "median": float(frame["residual"].median()),
            "underprediction_fraction": float((frame["residual"] > 0).mean()),
            "quantiles": quantiles,
        },
    }


def _build_pipeline(
    estimator: Any, numeric_cols: list[str], categorical_cols: list[str]
) -> TransformedTargetRegressor:
    numeric_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value=UNKNOWN_CATEGORY)),
            ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ],
        remainder="drop",
    )
    pipe = Pipeline([("preprocessor", preprocessor), ("estimator", estimator)])
    return TransformedTargetRegressor(
        regressor=pipe,
        func=np.log1p,
        inverse_func=np.expm1,
        check_inverse=False,
    )


def _candidates() -> list[tuple[str, Any]]:
    return [
        ("Ridge Regression", Ridge(alpha=3.0)),
        (
            "HistGradientBoosting",
            HistGradientBoostingRegressor(
                max_iter=250,
                learning_rate=0.06,
                max_leaf_nodes=31,
                min_samples_leaf=20,
                l2_regularization=0.1,
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "Random Forest",
            RandomForestRegressor(
                n_estimators=120,
                max_depth=18,
                min_samples_leaf=4,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
        (
            "Extra Trees",
            ExtraTreesRegressor(
                n_estimators=120,
                max_depth=18,
                min_samples_leaf=4,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
    ]


def _load_sg() -> tuple[pd.DataFrame, pd.Series, list[str], list[str], dict[str, list[str]]]:
    df = pd.read_csv(COUNTRIES_DATA_DIR / "SG" / "hdb_resale.csv")
    df["resale_price"] = pd.to_numeric(df["resale_price"], errors="coerce")
    df["floor_area_sqm"] = pd.to_numeric(df["floor_area_sqm"], errors="coerce")
    df["storey_midpoint"] = df["storey_range"].map(_parse_storey_midpoint)
    df["lease_commence_date"] = pd.to_numeric(df["lease_commence_date"], errors="coerce")
    month_dt = pd.to_datetime(df["month"], errors="coerce")
    df["sale_year"] = month_dt.dt.year
    df["sale_month"] = month_dt.dt.month
    df = df.dropna(subset=["resale_price", "floor_area_sqm", "storey_midpoint", "lease_commence_date", "sale_year", "sale_month"]).copy()
    df = df[(df["resale_price"] >= 100_000) & (df["resale_price"] <= 3_000_000)]

    numeric_cols = ["floor_area_sqm", "storey_midpoint", "lease_commence_date", "sale_year", "sale_month"]
    categorical_cols = ["town", "flat_type", "flat_model"]
    option_map = {
        "towns": "town",
        "flat_types": "flat_type",
        "flat_models": "flat_model",
    }
    return df[numeric_cols + categorical_cols].reset_index(drop=True), df["resale_price"].reset_index(drop=True), numeric_cols, categorical_cols, option_map


def _load_fr() -> tuple[pd.DataFrame, pd.Series, list[str], list[str], dict[str, list[str]]]:
    df = pd.read_csv(COUNTRIES_DATA_DIR / "FR" / "dvf_2024_selected_depts.csv", low_memory=False)
    # Deduplicate multi-lot mutations so one sale price isn't counted multiple times.
    df = df.drop_duplicates(subset=["id_mutation", "type_local", "surface_reelle_bati"]).copy()
    mutation_counts = df["id_mutation"].value_counts()
    single_lot_ids = mutation_counts[mutation_counts == 1].index
    df = df[df["id_mutation"].isin(single_lot_ids)].copy()

    df["valeur_fonciere"] = pd.to_numeric(df["valeur_fonciere"], errors="coerce")
    df["surface_reelle_bati"] = pd.to_numeric(df["surface_reelle_bati"], errors="coerce")
    df["nombre_pieces_principales"] = pd.to_numeric(df["nombre_pieces_principales"], errors="coerce")
    df["surface_terrain"] = pd.to_numeric(df["surface_terrain"], errors="coerce").fillna(0.0)
    df["code_departement"] = df["code_departement"].astype(str).str.zfill(2)
    df["nom_commune"] = df["nom_commune"].astype(str).str.strip()
    df["sale_month"] = pd.to_datetime(df["date_mutation"], errors="coerce").dt.month

    df = df.dropna(subset=["valeur_fonciere", "surface_reelle_bati", "nombre_pieces_principales", "sale_month"]).copy()
    df = df[
        (df["valeur_fonciere"] >= 35_000)
        & (df["valeur_fonciere"] <= 4_000_000)
        & (df["surface_reelle_bati"] >= 12)
        & (df["surface_reelle_bati"] <= 600)
        & (df["nombre_pieces_principales"] >= 1)
        & (df["nombre_pieces_principales"] <= 15)
    ].copy()
    # Check price/m2 sanity to strip mislabeled commercial bulk sales.
    ppsqm = df["valeur_fonciere"] / df["surface_reelle_bati"]
    df = df[(ppsqm >= 1_000) & (ppsqm <= 25_000)].copy()

    if len(df) > 35_000:
        df = df.sample(n=35_000, random_state=RANDOM_STATE)

    numeric_cols = ["surface_reelle_bati", "nombre_pieces_principales", "surface_terrain", "sale_month"]
    categorical_cols = ["code_departement", "nom_commune", "type_local"]
    option_map = {
        "departments": "code_departement",
        "communes": "nom_commune",
        "property_types": "type_local",
    }
    return df[numeric_cols + categorical_cols].reset_index(drop=True), df["valeur_fonciere"].reset_index(drop=True), numeric_cols, categorical_cols, option_map


def _load_gb() -> tuple[pd.DataFrame, pd.Series, list[str], list[str], dict[str, list[str]]]:
    cols = [
        "tx_id", "price", "date", "postcode", "property_type", "old_new", "duration",
        "paon", "saon", "street", "locality", "town", "district", "county", "ppd_type", "record_status",
    ]
    df = pd.read_csv(COUNTRIES_DATA_DIR / "GB" / "pp_monthly.csv", header=None, names=cols, low_memory=False)
    df = df[df["property_type"].isin(["D", "S", "T", "F"])].copy()
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["sale_year"] = pd.to_datetime(df["date"], errors="coerce").dt.year
    df["postcode_area"] = df["postcode"].map(_extract_uk_postcode_area)
    df["county"] = df["county"].astype(str).str.strip().str.title()
    df = df.dropna(subset=["price", "sale_year"]).copy()
    df = df[(df["price"] >= 30_000) & (df["price"] <= 4_000_000)].copy()

    if len(df) > 40_000:
        df = df.sample(n=40_000, random_state=RANDOM_STATE)

    numeric_cols = ["sale_year"]
    categorical_cols = ["county", "postcode_area", "property_type", "duration", "old_new"]
    option_map = {
        "counties": "county",
        "postcode_areas": "postcode_area",
        "property_types": "property_type",
        "durations": "duration",
        "old_new_options": "old_new",
    }
    return df[numeric_cols + categorical_cols].reset_index(drop=True), df["price"].reset_index(drop=True), numeric_cols, categorical_cols, option_map


def _load_au() -> tuple[pd.DataFrame, pd.Series, list[str], list[str], dict[str, list[str]]]:
    df = pd.read_csv(COUNTRIES_DATA_DIR / "AU" / "melb_data.csv")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    for col in ("Distance", "Rooms", "Bathroom", "Car", "Landsize", "BuildingArea", "YearBuilt"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Price", "Suburb", "Regionname", "Type"]).copy()
    df = df[(df["Price"] >= 100_000) & (df["Price"] <= 6_000_000)].copy()
    # Clip obvious data entry errors in YearBuilt / BuildingArea
    df.loc[(df["YearBuilt"] < 1830) | (df["YearBuilt"] > 2026), "YearBuilt"] = np.nan
    df.loc[(df["BuildingArea"] <= 10) | (df["BuildingArea"] > 3000), "BuildingArea"] = np.nan
    df.loc[(df["Landsize"] < 0) | (df["Landsize"] > 20000), "Landsize"] = np.nan

    numeric_cols = ["Distance", "Rooms", "Bathroom", "Car", "Landsize", "BuildingArea", "YearBuilt"]
    categorical_cols = ["Suburb", "Regionname", "Type"]
    option_map = {
        "suburbs": "Suburb",
        "regions": "Regionname",
        "property_types": "Type",
    }
    return df[numeric_cols + categorical_cols].reset_index(drop=True), df["Price"].reset_index(drop=True), numeric_cols, categorical_cols, option_map


def _load_in() -> tuple[pd.DataFrame, pd.Series, list[str], list[str], dict[str, list[str]]]:
    df = pd.read_csv(COUNTRIES_DATA_DIR / "IN" / "Bengaluru_House_Data.csv")
    df["total_sqft_num"] = df["total_sqft"].map(_parse_sqft)
    df["bhk"] = df["size"].map(_parse_bhk)
    df["bath"] = pd.to_numeric(df["bath"], errors="coerce")
    df["balcony"] = pd.to_numeric(df["balcony"], errors="coerce")
    df["price_inr"] = pd.to_numeric(df["price"], errors="coerce") * 100_000.0
    df["location"] = df["location"].astype(str).str.strip()
    df["area_type"] = df["area_type"].astype(str).str.strip()

    df = df.dropna(subset=["price_inr", "total_sqft_num", "bhk", "bath"]).copy()
    # Filter impossible sqft/bhk ratios & extreme listing typos
    df = df[
        (df["total_sqft_num"] >= 250)
        & (df["total_sqft_num"] <= 20_000)
        & (df["bhk"] >= 1)
        & (df["bhk"] <= 12)
        & (df["bath"] >= 1)
        & (df["bath"] <= df["bhk"] + 3)
        & (df["total_sqft_num"] / df["bhk"] >= 250)
        & (df["price_inr"] >= 1_000_000)
        & (df["price_inr"] <= 250_000_000)
    ].copy()
    df = df.drop(columns=["total_sqft"]).rename(columns={"total_sqft_num": "total_sqft"})

    numeric_cols = ["total_sqft", "bhk", "bath", "balcony"]
    categorical_cols = ["location", "area_type"]
    option_map = {
        "locations": "location",
        "area_types": "area_type",
    }
    return df[numeric_cols + categorical_cols].reset_index(drop=True), df["price_inr"].reset_index(drop=True), numeric_cols, categorical_cols, option_map


def _load_ae() -> tuple[pd.DataFrame, pd.Series, list[str], list[str], dict[str, list[str]]]:
    df = pd.read_parquet(COUNTRIES_DATA_DIR / "AE" / "dld_sales_transactions.parquet")
    df["sale_year"] = pd.to_datetime(df["instance_date"], errors="coerce").dt.year
    df = df[
        (df["usage_label"] == "Residential")
        & (df["property_type_label"].isin(["Unit", "Villa"]))
        & (df["quality_flags"] == 0)
        & (df["sale_year"].between(2024, 2026))
    ].copy()
    df["price_aed"] = pd.to_numeric(df["price_aed"], errors="coerce")
    df["area_sqm"] = pd.to_numeric(df["area_sqm"], errors="coerce")
    df["rooms_bucket"] = pd.to_numeric(df["rooms_bucket"], errors="coerce")
    df["has_parking"] = df["has_parking"].map({True: "Yes", False: "No"}).fillna("No")
    df["area_name_en"] = df["area_name_en"].astype(str).str.strip()
    df["reg_type_label"] = df["reg_type_label"].astype(str).str.strip()

    df = df.dropna(subset=["price_aed", "area_sqm", "rooms_bucket", "sale_year"]).copy()
    df = df[
        (df["price_aed"] >= 150_000)
        & (df["price_aed"] <= 40_000_000)
        & (df["area_sqm"] >= 18)
        & (df["area_sqm"] <= 3_000)
        & (df["rooms_bucket"] >= 0)
        & (df["rooms_bucket"] <= 10)
    ].copy()

    if len(df) > 40_000:
        df = df.sample(n=40_000, random_state=RANDOM_STATE)

    numeric_cols = ["area_sqm", "rooms_bucket", "sale_year"]
    categorical_cols = ["area_name_en", "property_type_label", "reg_type_label", "has_parking"]
    option_map = {
        "areas": "area_name_en",
        "property_types": "property_type_label",
        "reg_types": "reg_type_label",
        "parking_options": "has_parking",
    }
    return df[numeric_cols + categorical_cols].reset_index(drop=True), df["price_aed"].reset_index(drop=True), numeric_cols, categorical_cols, option_map


LOADERS = {
    "SG": _load_sg,
    "FR": _load_fr,
    "GB": _load_gb,
    "AU": _load_au,
    "IN": _load_in,
    "AE": _load_ae,
}


def train_country(code: str, manifest: dict[str, Any]) -> dict[str, Any]:
    config = COUNTRY_CONFIGS[code]
    print(f"\n================ {config.flag} {config.name} ({code} · {config.currency_code}) ================")
    X, y, numeric_cols, categorical_cols, option_map = LOADERS[code]()
    print(f"Cleaned rows: {len(X):,} | Target median: {y.median():,.0f} {config.currency_code}")

    # 70% train / 15% validation / 15% untouched test
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=RANDOM_STATE
    )

    # Fit category vocabularies STRICTLY on the training split (zero leakage!)
    form_options: dict[str, list[str]] = {}
    for opt_key, col in option_map.items():
        top_vals = _top_categories(X_train[col], max_count=120, min_freq=5)
        allowed = set(top_vals)
        X_train = X_train.copy()
        X_val = X_val.copy()
        X_test = X_test.copy()
        X_train[col] = _collapse_rare(X_train[col], allowed)
        X_val[col] = _collapse_rare(X_val[col], allowed)
        X_test[col] = _collapse_rare(X_test[col], allowed)
        opts = list(top_vals)
        if UNKNOWN_CATEGORY not in opts:
            opts.append(UNKNOWN_CATEGORY)
        form_options[opt_key] = opts

    comparison: list[dict[str, Any]] = []
    best_name = ""
    best_rmse = float("inf")
    best_pipeline: TransformedTargetRegressor | None = None

    for algo_name, estimator in _candidates():
        pipe = _build_pipeline(estimator, numeric_cols, categorical_cols)
        pipe.fit(X_train, y_train)
        val_pred = np.clip(pipe.predict(X_val), 0.0, None)
        val_metrics = _metrics(y_val.to_numpy(), val_pred)
        entry = {
            "model": algo_name,
            "validation_rmse": val_metrics["rmse"],
            "validation_mae": val_metrics["mae"],
            "validation_r2": val_metrics["r2"],
            "validation_rmsle": val_metrics["rmsle"],
        }
        comparison.append(entry)
        print(
            f"  {algo_name:22s} | val RMSE={val_metrics['rmse']:>12,.0f} "
            f"| MAE={val_metrics['mae']:>11,.0f} | R2={val_metrics['r2']:.3f}"
        )
        if val_metrics["rmse"] < best_rmse:
            best_rmse = val_metrics["rmse"]
            best_name = algo_name
            best_pipeline = pipe

    assert best_pipeline is not None
    test_pred = np.clip(best_pipeline.predict(X_test), 0.0, None)
    test_metrics = _metrics(y_test.to_numpy(), test_pred)
    print(
        f"  >>> SELECTED: {best_name} | UNTOUCHED TEST "
        f"RMSE={test_metrics['rmse']:,.0f} {config.currency_code} | "
        f"MAE={test_metrics['mae']:,.0f} | R2={test_metrics['r2']:.3f}"
    )

    # Permutation importance on a deterministic untouched test subsample
    sample_size = min(1500, len(X_test))
    X_imp = X_test.sample(n=sample_size, random_state=RANDOM_STATE)
    y_imp = y_test.loc[X_imp.index]
    perm = permutation_importance(
        best_pipeline,
        X_imp,
        y_imp,
        scoring="neg_root_mean_squared_error",
        n_repeats=4,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    importance = sorted(
        [
            {
                "feature": col,
                "importance_mean": float(max(0.0, perm.importances_mean[i])),
                "importance_std": float(perm.importances_std[i]),
            }
            for i, col in enumerate(X_imp.columns)
        ],
        key=lambda row: row["importance_mean"],
        reverse=True,
    )

    # Compute training-only defaults for the UI form
    form_defaults: dict[str, Any] = {}
    for col in numeric_cols:
        med = float(pd.to_numeric(X_train[col], errors="coerce").median())
        if col in {"Distance"}:
            form_defaults[col] = round(med, 1)
        elif col in {"floor_area_sqm", "surface_reelle_bati", "surface_terrain", "Landsize", "BuildingArea", "total_sqft", "area_sqm"}:
            form_defaults[col] = round(med, 0)
        else:
            form_defaults[col] = int(round(med))
    for col in categorical_cols:
        mode_vals = X_train[col][X_train[col] != UNKNOWN_CATEGORY].mode()
        form_defaults[col] = str(mode_vals.iloc[0]) if not mode_vals.empty else UNKNOWN_CATEGORY

    # Save model & report
    model_dir = COUNTRIES_MODELS_DIR / code
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "best_model.joblib"
    joblib.dump(best_pipeline, model_path)

    # Reload smoke check
    reloaded = joblib.load(model_path)
    smoke_val = float(reloaded.predict(X_test.head(1))[0])
    assert np.isfinite(smoke_val) and smoke_val > 0, f"Invalid smoke prediction for {code}: {smoke_val}"

    results_dir = COUNTRIES_RESULTS_DIR / code
    results_dir.mkdir(parents=True, exist_ok=True)
    eval_path = results_dir / "evaluation.json"

    evaluation = {
        "country_code": code,
        "country_name": config.name,
        "currency": config.currency_code,
        "market_scope": config.market_scope,
        "dataset": {
            "source": manifest.get(code, {}).get("source", config.dataset_source),
            "url": manifest.get(code, {}).get("url", config.dataset_url),
            "license": manifest.get(code, {}).get("license", config.dataset_license),
            "rows": int(len(X)),
            "train_rows": int(len(X_train)),
            "validation_rows": int(len(X_val)),
            "test_rows": int(len(X_test)),
            "predictor_count": int(len(numeric_cols) + len(categorical_cols)),
            "target_currency": config.currency_code,
            "target_median": float(y.median()),
            "target_min": float(y.min()),
            "target_max": float(y.max()),
        },
        "model_selection": {
            "selected_model": best_name,
            "selection_metric": "lowest validation RMSE (log1p target transformed back to local currency)",
            "candidates": [row["model"] for row in comparison],
            "reproducible_random_state": RANDOM_STATE,
            "numeric_features": numeric_cols,
            "categorical_features": categorical_cols,
        },
        "metrics": test_metrics,
        "metrics_label": "Untouched 15% held-out test set metrics",
        "final_holdout": {
            "status": "available",
            "metrics": test_metrics,
            "reason": f"Evaluated once on an untouched 15% test split ({len(X_test):,} rows) separated before preprocessing and model selection.",
        },
        "comparison": sorted(comparison, key=lambda r: r["validation_rmse"]),
        "feature_importance": importance,
        "feature_importance_note": (
            f"Permutation importance (negative RMSE) computed on a {sample_size:,}-row "
            "subsample of the untouched test split."
        ),
        "diagnostics": _diagnostics(y_test.to_numpy(), test_pred),
        "form_options": form_options,
        "form_defaults": form_defaults,
        "limitation_note": config.limitation_note,
    }
    eval_path.write_text(json.dumps(evaluation, indent=2), encoding="utf-8")

    return {
        "code": code,
        "name": config.name,
        "currency": config.currency_code,
        "rows": int(len(X)),
        "selected_model": best_name,
        "test_mae": round(test_metrics["mae"], 2),
        "test_rmse": round(test_metrics["rmse"], 2),
        "test_r2": round(test_metrics["r2"], 4),
    }


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.is_file() else {}
    summary: dict[str, Any] = {}
    for code in ORDERED_COUNTRY_CODES:
        if code in LOADERS:
            summary[code] = train_country(code, manifest)

    COUNTRIES_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = COUNTRIES_RESULTS_DIR / "registry_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nAll country models trained. Summary saved to {summary_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

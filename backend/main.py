"""Multi-country FastAPI service backed by independent fitted regression pipelines.

Preserves the existing US Ames Housing model and response contract untouched while
dynamically routing requests for other trained countries via country_registry.py.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = PROJECT_ROOT / "src"
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

from app.app import (  # noqa: E402
    FEATURE_IMPORTANCE_PATH,
    MODEL_COMPARISON_PATH,
    MODEL_PATH,
    REPORT_PATH,
    UNKNOWN_OPTION,
    _choice_options,
    _load_training_frame,
    _mode,
    _numeric_median,
    build_prediction_row,
    expected_model_columns,
    make_default_row,
    validate_property_inputs,
)
from house_price_prediction.country_registry import (  # noqa: E402
    COUNTRY_CONFIGS,
    ORDERED_COUNTRY_CODES,
    CountryConfig,
    convert_area,
    get_country_config,
)
from house_price_prediction.preprocessing import split_target  # noqa: E402

APP_TITLE = "EstateIQ API"
DEFAULT_CORS_ORIGINS = ("http://localhost:5173", "http://127.0.0.1:5173")
LOGGER = logging.getLogger(__name__)


def _configured_origins() -> list[str]:
    configured = os.getenv("ESTATEIQ_CORS_ORIGINS") or os.getenv("HOUSEPRICE_CORS_ORIGINS")
    if not configured:
        return list(DEFAULT_CORS_ORIGINS)
    origins = [origin.strip().rstrip("/") for origin in configured.split(",")]
    if not origins or any(not origin for origin in origins):
        raise ValueError("ESTATEIQ_CORS_ORIGINS must contain valid origins.")
    if "*" in origins:
        raise ValueError("Wildcard CORS origins are not allowed.")
    return origins


class LegacyUSPredictionRequest(BaseModel):
    """Flat US schema preserved for backward compatibility with existing clients/tests."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    country_code: str = Field(pattern=r"^US$")
    overall_quality: int = Field(ge=1, le=10)
    overall_condition: int = Field(ge=1, le=10)
    living_area: int = Field(gt=0, le=2_000_000)
    basement_area: int = Field(ge=0, le=2_000_000)
    lot_area: int = Field(gt=0, le=10_000_000)
    bedrooms: int = Field(ge=0, le=50)
    full_bath: int = Field(ge=0, le=20)
    half_bath: int = Field(ge=0, le=20)
    basement_full_bath: int | None = Field(default=None, ge=0, le=20)
    basement_half_bath: int | None = Field(default=None, ge=0, le=20)
    garage_capacity: int = Field(ge=0, le=20)
    garage_area: int = Field(ge=0, le=100_000)
    year_built: int = Field(ge=1800, le=2100)
    year_remodeled: int = Field(ge=1800, le=2100)
    year_sold: int = Field(ge=1800, le=2100)
    fireplaces: int = Field(ge=0, le=20)
    ms_subclass: int
    neighborhood: str
    house_style: str
    building_type: str
    kitchen_quality: str
    lot_shape: str
    central_air: str
    garage_type: str
    basement_quality: str


@lru_cache(maxsize=1)
def _load_resources() -> dict[str, Any]:
    """Load the saved US Ames pipeline, training-derived metadata, and real results."""
    for path in (MODEL_PATH, REPORT_PATH, MODEL_COMPARISON_PATH, FEATURE_IMPORTANCE_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required EstateIQ artifact is missing: {path}")

    model = joblib.load(MODEL_PATH)
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    comparison = pd.read_csv(MODEL_COMPARISON_PATH)
    importance = pd.read_csv(FEATURE_IMPORTANCE_PATH)
    full_frame, data_source = _load_training_frame(PROJECT_ROOT)
    predictors, _ = split_target(full_frame)
    feature_columns = expected_model_columns(model)
    default_row = make_default_row(predictors, feature_columns)

    if report["dataset"]["rows"] != len(predictors):
        raise ValueError("Evaluation report row count does not match the loaded training data.")
    if report["dataset"]["predictor_count"] != len(feature_columns):
        raise ValueError("Evaluation report predictor count does not match the saved pipeline.")

    option_columns = {
        "neighborhoods": ("Neighborhood", False),
        "house_styles": ("HouseStyle", False),
        "building_types": ("BldgType", False),
        "garage_types": ("GarageType", True),
        "basement_qualities": ("BsmtQual", True),
        "kitchen_qualities": ("KitchenQual", False),
        "lot_shapes": ("LotShape", False),
        "central_air_options": ("CentralAir", False),
    }
    form_options = {
        key: _choice_options(predictors, column, include_none=include_none)
        for key, (column, include_none) in option_columns.items()
    }
    form_options["ms_subclasses"] = sorted(
        int(value)
        for value in pd.to_numeric(predictors["MSSubClass"], errors="coerce")
        .dropna()
        .unique()
    )

    def numeric_default(column: str, fallback: float, *, integer: bool = True) -> int | float:
        value = _numeric_median(predictors, column, fallback)
        return int(round(value)) if integer else float(value)

    form_defaults: dict[str, int | float | str] = {
        "overall_quality": numeric_default("OverallQual", 5),
        "overall_condition": numeric_default("OverallCond", 5),
        "living_area": max(1, numeric_default("GrLivArea", 1500)),
        "basement_area": max(0, numeric_default("TotalBsmtSF", 0)),
        "lot_area": max(1, numeric_default("LotArea", 9000)),
        "bedrooms": max(0, numeric_default("BedroomAbvGr", 3)),
        "full_bath": max(0, numeric_default("FullBath", 2)),
        "half_bath": max(0, numeric_default("HalfBath", 0)),
        "basement_full_bath": max(0, numeric_default("BsmtFullBath", 0)),
        "basement_half_bath": max(0, numeric_default("BsmtHalfBath", 0)),
        "garage_capacity": max(0, numeric_default("GarageCars", 2)),
        "garage_area": max(0, numeric_default("GarageArea", 400)),
        "year_built": numeric_default("YearBuilt", 1990),
        "year_remodeled": numeric_default("YearRemodAdd", 1990),
        "year_sold": numeric_default("YrSold", 2008),
        "fireplaces": max(0, numeric_default("Fireplaces", 0)),
        "ms_subclass": int(
            min(
                form_options["ms_subclasses"],
                key=lambda value: abs(
                    value - _numeric_median(predictors, "MSSubClass", 20)
                ),
            )
        ),
        "neighborhood": _mode(predictors, "Neighborhood", form_options["neighborhoods"][0]),
        "house_style": _mode(predictors, "HouseStyle", form_options["house_styles"][0]),
        "building_type": _mode(predictors, "BldgType", form_options["building_types"][0]),
        "kitchen_quality": _mode(
            predictors, "KitchenQual", form_options["kitchen_qualities"][0]
        ),
        "lot_shape": _mode(predictors, "LotShape", form_options["lot_shapes"][0]),
        "central_air": _mode(predictors, "CentralAir", "Y"),
        "garage_type": _mode(predictors, "GarageType", "Attchd"),
        "basement_quality": _mode(predictors, "BsmtQual", "TA"),
    }

    cv_metrics = report["tuned_cross_validation"]["metrics_on_out_of_fold_predictions"]
    comparison_columns = {
        "model": "model",
        "cv_rmse_mean": "cv_rmse_mean",
        "cv_rmse_std": "cv_rmse_std",
        "validation_rmse": "validation_rmse",
        "validation_mae": "validation_mae",
        "validation_r2": "validation_r2",
    }
    comparison_records = [
        {
            output: (str(row[column]) if output == "model" else float(row[column]))
            for output, column in comparison_columns.items()
        }
        for row in comparison.to_dict(orient="records")
    ]
    importance_records = [
        {
            "feature": str(row["feature"]),
            "importance_mean": float(row["importance_mean"]),
            "importance_std": float(row["importance_std"]),
        }
        for row in importance.head(10).to_dict(orient="records")
    ]

    return {
        "model": model,
        "predictors": predictors,
        "default_row": default_row,
        "feature_columns": feature_columns,
        "report": report,
        "data_source": data_source,
        "form_options": form_options,
        "form_defaults": form_defaults,
        "comparison": comparison_records,
        "available_algorithms": [record["model"] for record in comparison_records],
        "importance": importance_records,
        "cv_metrics": {key: float(value) for key, value in cv_metrics.items()},
    }


@lru_cache(maxsize=16)
def _load_country_resources(code: str) -> dict[str, Any]:
    """Load an independent country model & evaluation artifact from the registry."""
    config = get_country_config(code)
    if config is None:
        raise KeyError(f"Unknown country code: {code}")
    model_file = config.model_file()
    eval_file = config.evaluation_file()
    if model_file is None or eval_file is None or not model_file.is_file() or not eval_file.is_file():
        raise FileNotFoundError(f"Model artifacts unavailable for {code}.")

    model = joblib.load(model_file)
    evaluation = json.loads(eval_file.read_text(encoding="utf-8"))
    return {"config": config, "model": model, "evaluation": evaluation}


def _resources_or_503() -> dict[str, Any]:
    try:
        return _load_resources()
    except (FileNotFoundError, ValueError, OSError, KeyError):
        LOGGER.exception("EstateIQ model resources could not be loaded.")
        raise HTTPException(
            status_code=503,
            detail="EstateIQ model resources are unavailable. Please try again later.",
        ) from None


def _country_summary(config: CountryConfig) -> dict[str, Any]:
    available = config.is_model_available()
    selected_model: str | None = None
    dataset_rows: int | None = None
    metrics_summary: dict[str, Any] | None = None

    if available:
        try:
            if config.code == "US":
                res = _load_resources()
                selected_model = str(res["report"]["model_selection"]["selected_model"])
                dataset_rows = int(res["report"]["dataset"]["rows"])
                metrics_summary = {
                    **res["cv_metrics"],
                    "label": str(res["report"]["tuned_cross_validation"]["status"]),
                }
            else:
                res = _load_country_resources(config.code)
                ev = res["evaluation"]
                selected_model = str(ev["model_selection"]["selected_model"])
                dataset_rows = int(ev["dataset"]["rows"])
                metrics_summary = {
                    **ev["metrics"],
                    "label": str(ev["metrics_label"]),
                }
        except (FileNotFoundError, ValueError, OSError, KeyError):
            LOGGER.exception("Could not summarize resources for country %s", config.code)
            available = False

    return {
        "code": config.code,
        "name": config.name,
        "flag": config.flag,
        "currency_code": config.currency_code,
        "currency_symbol": config.currency_symbol,
        "locale": config.locale,
        "market_scope": config.market_scope,
        "native_area_unit": config.native_area_unit,
        "supported_area_units": list(config.supported_area_units),
        "model_available": available,
        "status": "available" if available else "coming_soon",
        "selected_model": selected_model,
        "dataset_rows": dataset_rows,
        "metrics_summary": metrics_summary,
        "dataset_source": config.dataset_source,
        "dataset_url": config.dataset_url,
        "dataset_license": config.dataset_license,
        "limitation_note": config.limitation_note,
        "unavailable_reason": None if available else config.unavailable_reason,
    }


def _build_us_model_info() -> dict[str, Any]:
    config = COUNTRY_CONFIGS["US"]
    resources = _resources_or_503()
    report = resources["report"]
    final_holdout = report["final_holdout_evaluation"]
    error_analysis = report["systematic_error_analysis"]
    return {
        "country_code": "US",
        "country_name": config.name,
        "currency": config.currency_code,
        "currency_symbol": config.currency_symbol,
        "locale": config.locale,
        "market_scope": config.market_scope,
        "native_area_unit": config.native_area_unit,
        "supported_area_units": list(config.supported_area_units),
        "limitation_note": config.limitation_note,
        "model": {
            "selected_algorithm": report["model_selection"]["selected_model"],
            "best_parameters": report["model_selection"]["best_parameters"],
            "artifact": "models/tuned_best_model.joblib",
        },
        "dataset": {
            "source": resources["data_source"],
            "rows": int(report["dataset"]["rows"]),
            "predictor_count": int(report["dataset"]["predictor_count"]),
            "target": report["dataset"]["target"],
            "kaggle_test_csv_used": bool(report["dataset"]["kaggle_test_csv_used"]),
            "license": config.dataset_license,
            "url": config.dataset_url,
        },
        "metrics": resources["cv_metrics"],
        "metrics_label": report["tuned_cross_validation"]["status"],
        "selection_metric": report["model_selection"]["selection_metric"],
        "final_holdout": {
            "status": final_holdout["status"],
            "metrics": final_holdout["metrics"],
            "reason": final_holdout["reason"],
        },
        "comparison": resources["comparison"],
        "available_algorithms": resources["available_algorithms"],
        "feature_importance": resources["importance"],
        "feature_importance_note": report["feature_importance"]["interpretation"],
        "diagnostics": {
            "source": (
                "Three-fold cross-validation out-of-fold predictions; "
                "development diagnostics, not final test results."
            ),
            "actual_vs_predicted_by_quintile": [
                {
                    "price_quintile": int(row["price_quintile"]),
                    "count": int(row["count"]),
                    "actual_mean": float(row["actual_mean"]),
                    "predicted_mean": float(row["predicted_mean"]),
                    "mean_actual_minus_predicted": float(
                        row["mean_actual_minus_predicted"]
                    ),
                    "mean_absolute_error": float(row["mean_absolute_error"]),
                }
                for row in error_analysis["by_actual_price_quintile"]
            ],
            "residual_summary": {
                "definition": error_analysis["residual_definition"],
                "mean": float(error_analysis["mean_residual"]),
                "median": float(error_analysis["median_residual"]),
                "underprediction_fraction": float(
                    error_analysis["underprediction_fraction"]
                ),
                "quantiles": [
                    {"percentile": float(percentile), "residual": float(value)}
                    for percentile, value in error_analysis["residual_quantiles"].items()
                ],
            },
        },
        "form_schema": [],
        "form_options": resources["form_options"],
        "form_defaults": resources["form_defaults"],
    }


def _build_country_model_info(code: str) -> dict[str, Any]:
    config = get_country_config(code)
    if config is None:
        raise HTTPException(status_code=404, detail=f"Unknown country code: {code}.")
    if code == "US":
        return _build_us_model_info()
    if not config.is_model_available():
        raise HTTPException(
            status_code=404,
            detail=(
                config.unavailable_reason
                or f"No trained property valuation model is available for {config.name}."
            ),
        )

    try:
        loaded = _load_country_resources(code)
    except (FileNotFoundError, ValueError, OSError, KeyError):
        LOGGER.exception("Country model resources failed to load for %s", code)
        raise HTTPException(
            status_code=503,
            detail=f"Model resources for {config.name} are unavailable. Please try again later.",
        ) from None

    ev = loaded["evaluation"]
    return {
        "country_code": config.code,
        "country_name": config.name,
        "currency": config.currency_code,
        "currency_symbol": config.currency_symbol,
        "locale": config.locale,
        "market_scope": config.market_scope,
        "native_area_unit": config.native_area_unit,
        "supported_area_units": list(config.supported_area_units),
        "limitation_note": config.limitation_note,
        "model": {
            "selected_algorithm": ev["model_selection"]["selected_model"],
            "best_parameters": {},
            "artifact": config.model_path,
        },
        "dataset": {
            "source": ev["dataset"]["source"],
            "rows": int(ev["dataset"]["rows"]),
            "train_rows": int(ev["dataset"]["train_rows"]),
            "validation_rows": int(ev["dataset"]["validation_rows"]),
            "test_rows": int(ev["dataset"]["test_rows"]),
            "predictor_count": int(ev["dataset"]["predictor_count"]),
            "target": f"Price ({config.currency_code})",
            "kaggle_test_csv_used": False,
            "license": ev["dataset"].get("license"),
            "url": ev["dataset"].get("url"),
        },
        "metrics": ev["metrics"],
        "metrics_label": ev["metrics_label"],
        "selection_metric": ev["model_selection"]["selection_metric"],
        "final_holdout": ev["final_holdout"],
        "comparison": ev["comparison"],
        "available_algorithms": ev["model_selection"]["candidates"],
        "feature_importance": ev["feature_importance"],
        "feature_importance_note": ev["feature_importance_note"],
        "diagnostics": ev["diagnostics"],
        "form_schema": [spec.to_dict() for spec in config.fields],
        "form_options": ev["form_options"],
        "form_defaults": ev["form_defaults"],
    }


def _predict_us(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        request = LegacyUSPredictionRequest.model_validate(payload)
    except ValidationError as error:
        raise HTTPException(status_code=422, detail=error.errors()) from error

    resources = _resources_or_503()
    values = request.model_dump(exclude={"country_code"})
    defaults = resources["form_defaults"]
    for key in ("basement_full_bath", "basement_half_bath"):
        if values[key] is None:
            values[key] = defaults[key]

    choices_by_field = {
        "neighborhood": "neighborhoods",
        "house_style": "house_styles",
        "building_type": "building_types",
        "garage_type": "garage_types",
        "basement_quality": "basement_qualities",
        "kitchen_quality": "kitchen_qualities",
        "lot_shape": "lot_shapes",
        "central_air": "central_air_options",
    }
    for field, option_group in choices_by_field.items():
        if values[field] not in resources["form_options"][option_group]:
            raise HTTPException(
                status_code=422,
                detail=f"{field.replace('_', ' ').title()} must be a listed training category or '{UNKNOWN_OPTION}'.",
            )
    if values["ms_subclass"] not in resources["form_options"]["ms_subclasses"]:
        raise HTTPException(
            status_code=422,
            detail="Dwelling type code must match a supported Ames category.",
        )

    try:
        validate_property_inputs(values)
    except (ValueError, TypeError, KeyError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    try:
        input_row = build_prediction_row(
            values,
            resources["default_row"],
            resources["predictors"],
            resources["feature_columns"],
        )
        predicted_price = float(resources["model"].predict(input_row)[0])
    except (ValueError, TypeError, KeyError):
        LOGGER.exception("EstateIQ US prediction failed during pipeline execution.")
        raise HTTPException(
            status_code=500,
            detail="The prediction could not be completed. Please try again later.",
        ) from None

    if not np.isfinite(predicted_price) or predicted_price < 0:
        raise HTTPException(
            status_code=500,
            detail="The trained model returned a non-finite or negative estimate.",
        )

    config = COUNTRY_CONFIGS["US"]
    return {
        "country_code": "US",
        "country_name": config.name,
        "market_scope": config.market_scope,
        "prediction": predicted_price,
        "prediction_usd": predicted_price,
        "selected_model": resources["report"]["model_selection"]["selected_model"],
        "currency": "USD",
        "currency_symbol": "$",
        "locale": config.locale,
        "area_unit_used": "sqft",
        "metrics_summary": {
            **resources["cv_metrics"],
            "label": str(resources["report"]["tuned_cross_validation"]["status"]),
        },
        "note": (
            "Model estimate only. Features not entered in the form use "
            "labeled-training medians or modes."
        ),
        "is_official_valuation": False,
    }


def _predict_country(config: CountryConfig, payload: dict[str, Any]) -> dict[str, Any]:
    if not config.is_model_available():
        raise HTTPException(
            status_code=422,
            detail=(
                config.unavailable_reason
                or f"No trained property valuation model is available for {config.name}."
            ),
        )

    features = payload.get("features")
    if not isinstance(features, dict):
        raise HTTPException(
            status_code=422,
            detail=f"Prediction request for {config.name} must include a 'features' object.",
        )

    requested_area_unit = payload.get("area_unit") or config.native_area_unit
    if config.native_area_unit is not None and requested_area_unit not in config.supported_area_units:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported area unit {requested_area_unit!r} for {config.name}.",
        )

    try:
        loaded = _load_country_resources(config.code)
    except (FileNotFoundError, ValueError, OSError, KeyError):
        LOGGER.exception("Failed to load resources for %s", config.code)
        raise HTTPException(
            status_code=503,
            detail=f"Model resources for {config.name} are unavailable. Please try again later.",
        ) from None

    ev = loaded["evaluation"]
    form_options: dict[str, list[str]] = ev["form_options"]
    numeric_cols: list[str] = ev["model_selection"]["numeric_features"]
    categorical_cols: list[str] = ev["model_selection"]["categorical_features"]
    row_dict: dict[str, Any] = {}

    for spec in config.fields:
        raw_value = features.get(spec.name)
        if raw_value is None or (isinstance(raw_value, str) and not raw_value.strip()):
            if spec.required:
                raise HTTPException(
                    status_code=422,
                    detail=f"{spec.label} is required.",
                )
            row_dict[spec.name] = np.nan
            continue

        if spec.kind in {"number", "range"}:
            if isinstance(raw_value, bool):
                raise HTTPException(status_code=422, detail=f"{spec.label} must be a valid number.")
            try:
                num = float(raw_value)
            except (TypeError, ValueError):
                raise HTTPException(status_code=422, detail=f"{spec.label} must be a valid number.") from None
            if not np.isfinite(num):
                raise HTTPException(status_code=422, detail=f"{spec.label} must be finite.")
            if spec.is_area and config.native_area_unit and requested_area_unit:
                num = convert_area(num, requested_area_unit, config.native_area_unit)
            if spec.min_value is not None and num < spec.min_value:
                raise HTTPException(
                    status_code=422,
                    detail=f"{spec.label} must be at least {spec.min_value:g}"
                    + (f" {config.native_area_unit}." if spec.is_area and config.native_area_unit else "."),
                )
            if spec.max_value is not None and num > spec.max_value:
                raise HTTPException(
                    status_code=422,
                    detail=f"{spec.label} must be no greater than {spec.max_value:g}"
                    + (f" {config.native_area_unit}." if spec.is_area and config.native_area_unit else "."),
                )
            if spec.integer_only and not spec.is_area and not num.is_integer():
                raise HTTPException(status_code=422, detail=f"{spec.label} must be a whole number.")
            row_dict[spec.name] = int(round(num)) if (spec.integer_only and not spec.is_area) else num
        elif spec.kind == "select":
            text = str(raw_value).strip()
            allowed = form_options.get(spec.options_key or "", [])
            if allowed and text not in allowed:
                raise HTTPException(
                    status_code=422,
                    detail=f"{spec.label} must be one of the supported training categories.",
                )
            row_dict[spec.name] = text

    ordered_cols = numeric_cols + categorical_cols
    input_df = pd.DataFrame([{col: row_dict.get(col, np.nan) for col in ordered_cols}], columns=ordered_cols)

    try:
        predicted = float(loaded["model"].predict(input_df)[0])
    except Exception:
        LOGGER.exception("Country prediction failed for %s", config.code)
        raise HTTPException(
            status_code=500,
            detail=f"The {config.name} prediction could not be completed. Please try again.",
        ) from None

    if not np.isfinite(predicted) or predicted < 0:
        raise HTTPException(
            status_code=500,
            detail="The trained model returned a non-finite or negative estimate.",
        )

    return {
        "country_code": config.code,
        "country_name": config.name,
        "market_scope": config.market_scope,
        "prediction": predicted,
        "selected_model": ev["model_selection"]["selected_model"],
        "currency": config.currency_code,
        "currency_symbol": config.currency_symbol,
        "locale": config.locale,
        "area_unit_used": requested_area_unit if config.native_area_unit else None,
        "metrics_summary": {
            **ev["metrics"],
            "label": str(ev["metrics_label"]),
        },
        "note": config.limitation_note,
        "is_official_valuation": False,
    }


app = FastAPI(
    title=APP_TITLE,
    description="EstateIQ — Intelligence Behind Every Property Value. Multi-country property valuation API.",
    version="2.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_configured_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


@app.middleware("http")
async def add_security_headers(request: Any, call_next: Any) -> Any:
    """Attach standard defensive HTTP headers to every API response."""
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    if request.url.path == "/api/predict":
        response.headers.setdefault("Cache-Control", "no-store")
    return response


@app.get("/api/countries")
def list_countries() -> dict[str, Any]:
    """Return every target country with its real model availability and metadata."""
    items = [_country_summary(COUNTRY_CONFIGS[code]) for code in ORDERED_COUNTRY_CODES]
    supported = sum(1 for item in items if item["model_available"])
    return {
        "countries": items,
        "supported_count": supported,
        "total_count": len(items),
    }


@app.get("/api/health")
def health() -> dict[str, Any]:
    """Report healthy when the primary US model loads and list all available country models."""
    resources = _resources_or_503()
    available_codes = [
        code for code in ORDERED_COUNTRY_CODES if COUNTRY_CONFIGS[code].is_model_available()
    ]
    return {
        "status": "ok",
        "model_loaded": True,
        "selected_model": resources["report"]["model_selection"]["selected_model"],
        "available_countries": available_codes,
        "supported_count": len(available_codes),
    }


@app.get("/api/model-info")
def model_info(
    country: str = Query(default="US", min_length=2, max_length=2, pattern=r"^[A-Za-z]{2}$"),
) -> dict[str, Any]:
    """Return dataset, metrics, comparison, importance, and form schema for a country."""
    return _build_country_model_info(country.upper())


@app.post("/api/predict")
def predict(payload: dict[str, Any]) -> dict[str, Any]:
    """Route prediction requests to the requested country's independent model pipeline."""
    country_code = payload.get("country_code")
    if not isinstance(country_code, str) or not country_code.strip():
        raise HTTPException(
            status_code=422,
            detail="country_code is required.",
        )
    code = country_code.strip().upper()
    config = get_country_config(code)
    if config is None:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported country code: {code}.",
        )

    if code == "US":
        if "features" in payload and isinstance(payload["features"], dict):
            flat_us = {"country_code": "US", **payload["features"]}
            return _predict_us(flat_us)
        return _predict_us(payload)

    return _predict_country(config, payload)

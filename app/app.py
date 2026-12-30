"""Streamlit interface for the trained Ames house-price model."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = PROJECT_ROOT / "src"
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

from house_price_prediction.preprocessing import split_target  # noqa: E402
from house_price_prediction.train import _load_training_frame  # noqa: E402

MODEL_PATH = PROJECT_ROOT / "models" / "tuned_best_model.joblib"
REPORT_PATH = PROJECT_ROOT / "reports" / "results" / "final_evaluation.json"
MODEL_COMPARISON_PATH = PROJECT_ROOT / "reports" / "results" / "model_comparison.csv"
FEATURE_IMPORTANCE_PATH = PROJECT_ROOT / "reports" / "results" / "feature_importance.csv"
UNKNOWN_OPTION = "Other / not listed"
STRUCTURAL_ABSENCE_CATEGORIES = {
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
}


@st.cache_resource
def load_saved_model() -> Any:
    """Load the selected fitted pipeline once per Streamlit server process."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}. Run "
            "python src\\evaluate.py from the project root first."
        )
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_reference_data() -> tuple[pd.DataFrame, str]:
    """Load the labeled training source for form defaults and categories only."""
    frame, source = _load_training_frame(PROJECT_ROOT)
    if "SalePrice" not in frame.columns:
        raise ValueError("The training source is missing the SalePrice target.")
    predictors, _ = split_target(frame)
    return predictors, source


@st.cache_data
def load_evaluation_report() -> dict[str, Any]:
    if not REPORT_PATH.is_file():
        raise FileNotFoundError(f"Model evaluation report not found: {REPORT_PATH}")
    return json.loads(REPORT_PATH.read_text(encoding="utf-8"))


def expected_model_columns(model: Any) -> list[str]:
    """Read the exact raw feature names and order stored by the fitted pipeline."""
    try:
        feature_engineer = (
            model.regressor_.named_steps["preprocessor"]
            .named_steps["feature_engineering"]
        )
        return list(feature_engineer.feature_names_in_)
    except (AttributeError, KeyError) as error:
        raise ValueError(
            "The saved model does not expose the expected fitted Ames pipeline."
        ) from error


def make_default_row(
    reference_data: pd.DataFrame, expected_columns: list[str]
) -> pd.DataFrame:
    """Build raw model inputs from training-only numeric medians/category modes."""
    missing_columns = sorted(set(expected_columns) - set(reference_data.columns))
    if missing_columns:
        raise ValueError(
            "Reference data does not match the saved model schema; missing "
            f"columns: {missing_columns}."
        )

    values: dict[str, Any] = {}
    for column in expected_columns:
        series = reference_data[column]
        if pd.api.types.is_numeric_dtype(series):
            median = pd.to_numeric(series, errors="coerce").median()
            values[column] = 0 if pd.isna(median) else median
        else:
            modes = series.dropna().mode()
            values[column] = modes.iloc[0] if not modes.empty else "Missing"
    return pd.DataFrame([values], columns=expected_columns)


def validate_property_inputs(values: dict[str, Any]) -> None:
    """Reject invalid or structurally contradictory user-entered property data."""
    positive_fields = ("living_area", "lot_area")
    for field in positive_fields:
        if not np.isfinite(float(values[field])) or float(values[field]) <= 0:
            raise ValueError(f"{field.replace('_', ' ').title()} must be greater than zero.")

    nonnegative_fields = (
        "bedrooms",
        "full_bath",
        "half_bath",
        "basement_full_bath",
        "basement_half_bath",
        "basement_area",
        "garage_capacity",
        "garage_area",
        "fireplaces",
    )
    for field in nonnegative_fields:
        value = float(values[field])
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{field.replace('_', ' ').title()} cannot be negative.")

    if not 1 <= int(values["overall_quality"]) <= 10:
        raise ValueError("Overall quality must be between 1 and 10.")

    year_built = int(values["year_built"])
    year_remodeled = int(values["year_remodeled"])
    year_sold = int(values["year_sold"])
    if year_built < 1800 or year_built > year_sold:
        raise ValueError("Year built must be between 1800 and the reference sale year.")
    if year_remodeled < year_built or year_remodeled > year_sold:
        raise ValueError(
            "Year remodeled must be on or after the build year and no later "
            "than the reference sale year."
        )

    garage_absent = values["garage_type"] == "None"
    if (int(values["garage_capacity"]) == 0) != garage_absent:
        raise ValueError(
            "Choose garage type 'None' exactly when garage capacity is zero."
        )
    if garage_absent and float(values["garage_area"]) != 0:
        raise ValueError("Garage area must be zero when the property has no garage.")
    if not garage_absent and float(values["garage_area"]) <= 0:
        raise ValueError("Garage area must be greater than zero when a garage is present.")

    basement_absent = float(values["basement_area"]) == 0
    if (values["basement_quality"] == "None") != basement_absent:
        raise ValueError(
            "Choose basement quality 'None' exactly when basement area is zero."
        )
    if basement_absent and (
        int(values["basement_full_bath"]) or int(values["basement_half_bath"])
    ):
        raise ValueError("Basement bathrooms must be zero when there is no basement.")


def _choice_options(
    reference_data: pd.DataFrame, column: str, *, include_none: bool = False
) -> list[str]:
    observed_values = {
        (
            "None"
            if column in STRUCTURAL_ABSENCE_CATEGORIES
            and str(value).strip() in {"NA", "None"}
            else str(value)
        )
        for value in reference_data[column].dropna().unique()
    }
    observed = sorted(observed_values)
    if include_none and "None" not in observed:
        observed.insert(0, "None")
    if UNKNOWN_OPTION not in observed:
        observed.append(UNKNOWN_OPTION)
    return observed


def _mode(reference_data: pd.DataFrame, column: str, fallback: str) -> str:
    modes = reference_data[column].dropna().astype(str).mode()
    if modes.empty:
        return fallback
    value = str(modes.iloc[0])
    if column in STRUCTURAL_ABSENCE_CATEGORIES and value.strip() in {"NA", "None"}:
        return "None"
    return value


def _numeric_median(
    reference_data: pd.DataFrame, column: str, fallback: float
) -> float:
    value = pd.to_numeric(reference_data[column], errors="coerce").median()
    return fallback if pd.isna(value) else float(value)


def _set_area_components(
    row: pd.DataFrame,
    reference_data: pd.DataFrame,
    total_area: int,
    component_columns: tuple[str, ...],
) -> None:
    """Scale training-median components to be consistent with user-entered total."""
    medians = (
        pd.to_numeric(reference_data[list(component_columns)].stack(), errors="coerce")
        .groupby(level=1)
        .median()
    )
    proportions = np.array(
        [max(float(medians.get(column, 0.0)), 0.0) for column in component_columns]
    )
    if proportions.sum() == 0:
        proportions[-1] = 1.0
    scaled = np.rint(proportions / proportions.sum() * total_area).astype(int)
    scaled[int(np.argmax(proportions))] += total_area - int(scaled.sum())
    for column, value in zip(component_columns, scaled, strict=True):
        if column in row.columns:
            row.loc[0, column] = int(value)


def build_prediction_row(
    values: dict[str, Any],
    template: pd.DataFrame,
    reference_data: pd.DataFrame,
    expected_columns: list[str],
) -> pd.DataFrame:
    """Apply validated user inputs to a full, correctly ordered model row."""
    validate_property_inputs(values)
    if list(template.columns) != expected_columns:
        raise ValueError("Default row columns do not match the fitted model schema.")
    row = template.copy(deep=True)

    direct_fields = {
        "overall_quality": "OverallQual",
        "overall_condition": "OverallCond",
        "living_area": "GrLivArea",
        "basement_area": "TotalBsmtSF",
        "lot_area": "LotArea",
        "bedrooms": "BedroomAbvGr",
        "full_bath": "FullBath",
        "half_bath": "HalfBath",
        "basement_full_bath": "BsmtFullBath",
        "basement_half_bath": "BsmtHalfBath",
        "garage_capacity": "GarageCars",
        "garage_area": "GarageArea",
        "year_built": "YearBuilt",
        "year_remodeled": "YearRemodAdd",
        "year_sold": "YrSold",
        "fireplaces": "Fireplaces",
        "ms_subclass": "MSSubClass",
    }
    for input_name, feature_name in direct_fields.items():
        if feature_name in row.columns:
            row.loc[0, feature_name] = values[input_name]

    for input_name, feature_name in (
        ("neighborhood", "Neighborhood"),
        ("house_style", "HouseStyle"),
        ("building_type", "BldgType"),
        ("kitchen_quality", "KitchenQual"),
        ("lot_shape", "LotShape"),
        ("central_air", "CentralAir"),
        ("garage_type", "GarageType"),
        ("basement_quality", "BsmtQual"),
    ):
        if feature_name in row.columns:
            value = values[input_name]
            row.loc[0, feature_name] = (
                f"__unseen_{feature_name.lower()}__"
                if value == UNKNOWN_OPTION
                else value
            )

    if int(values["garage_capacity"]) == 0:
        for column in ("GarageType", "GarageFinish", "GarageQual", "GarageCond"):
            if column in row.columns:
                row.loc[0, column] = "None"
        for column in ("GarageYrBlt", "GarageCars", "GarageArea"):
            if column in row.columns:
                row.loc[0, column] = 0
    elif "GarageYrBlt" in row.columns:
        row.loc[0, "GarageYrBlt"] = min(
            _numeric_median(reference_data, "GarageYrBlt", values["year_built"]),
            values["year_built"],
        )

    if int(values["basement_area"]) == 0:
        for column in (
            "BsmtQual",
            "BsmtCond",
            "BsmtExposure",
            "BsmtFinType1",
            "BsmtFinType2",
        ):
            if column in row.columns:
                row.loc[0, column] = "None"
        for column in (
            "BsmtFinSF1",
            "BsmtFinSF2",
            "BsmtUnfSF",
            "TotalBsmtSF",
            "BsmtFullBath",
            "BsmtHalfBath",
        ):
            if column in row.columns:
                row.loc[0, column] = 0
    else:
        _set_area_components(
            row,
            reference_data,
            int(values["basement_area"]),
            ("BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF"),
        )

    _set_area_components(
        row,
        reference_data,
        int(values["living_area"]),
        ("1stFlrSF", "2ndFlrSF"),
    )
    if "LowQualFinSF" in row.columns:
        row.loc[0, "LowQualFinSF"] = 0

    return row.loc[:, expected_columns]


def _render_prediction_form(
    model: Any,
    reference_data: pd.DataFrame,
    default_row: pd.DataFrame,
) -> None:
    st.subheader("Property details")
    st.info(
        "The model uses 80 predictors. This form collects key characteristics; "
        "other features default to medians/modes from the labeled training data. "
        "The estimate assumes those unentered features are typical."
    )

    year_sold_default = int(round(_numeric_median(reference_data, "YrSold", 2008)))
    year_min = 1800
    year_max = max(2050, year_sold_default)
    neighborhoods = _choice_options(reference_data, "Neighborhood")
    styles = _choice_options(reference_data, "HouseStyle")
    building_types = _choice_options(reference_data, "BldgType")
    garage_types = _choice_options(reference_data, "GarageType", include_none=True)
    basement_qualities = _choice_options(
        reference_data, "BsmtQual", include_none=True
    )
    kitchen_qualities = _choice_options(reference_data, "KitchenQual")
    lot_shapes = _choice_options(reference_data, "LotShape")
    subclasses = sorted(
        int(value)
        for value in pd.to_numeric(reference_data["MSSubClass"], errors="coerce")
        .dropna()
        .unique()
    )
    if not subclasses:
        subclasses = [20]

    with st.form("property_prediction_form"):
        st.markdown("#### Main characteristics")
        first, second = st.columns(2)
        with first:
            overall_quality = st.slider(
                "Overall quality (1–10)",
                min_value=1,
                max_value=10,
                value=int(round(_numeric_median(reference_data, "OverallQual", 5))),
                key="overall_quality",
                help="Overall material and finish quality from the Ames rating scale.",
            )
            living_area = st.number_input(
                "Above-grade living area (sq ft)",
                min_value=1,
                max_value=2_000_000,
                value=max(1, int(round(_numeric_median(reference_data, "GrLivArea", 1500)))),
                key="living_area",
            )
            basement_area = st.number_input(
                "Basement area (sq ft)",
                min_value=0,
                max_value=2_000_000,
                value=max(0, int(round(_numeric_median(reference_data, "TotalBsmtSF", 0)))),
                key="basement_area",
            )
            lot_area = st.number_input(
                "Lot area (sq ft)",
                min_value=1,
                max_value=10_000_000,
                value=max(1, int(round(_numeric_median(reference_data, "LotArea", 9000)))),
                key="lot_area",
            )
            bedrooms = st.number_input(
                "Bedrooms above grade",
                min_value=0,
                max_value=50,
                value=max(0, int(round(_numeric_median(reference_data, "BedroomAbvGr", 3)))),
                key="bedrooms",
            )
            full_bath = st.number_input(
                "Full bathrooms above grade",
                min_value=0,
                max_value=20,
                value=max(0, int(round(_numeric_median(reference_data, "FullBath", 2)))),
                key="full_bath",
            )
            half_bath = st.number_input(
                "Half bathrooms above grade",
                min_value=0,
                max_value=20,
                value=max(0, int(round(_numeric_median(reference_data, "HalfBath", 0)))),
                key="half_bath",
            )
        with second:
            garage_capacity = st.number_input(
                "Garage capacity (cars)",
                min_value=0,
                max_value=20,
                value=max(0, int(round(_numeric_median(reference_data, "GarageCars", 2)))),
                key="garage_capacity",
            )
            garage_area = st.number_input(
                "Garage area (sq ft)",
                min_value=0,
                max_value=100_000,
                value=max(0, int(round(_numeric_median(reference_data, "GarageArea", 400)))),
                key="garage_area",
            )
            year_built = st.number_input(
                "Year built",
                min_value=year_min,
                max_value=year_max,
                value=min(
                    year_sold_default,
                    max(
                        year_min,
                        int(round(_numeric_median(reference_data, "YearBuilt", 1990))),
                    ),
                ),
                key="year_built",
            )
            year_remodeled = st.number_input(
                "Year remodeled",
                min_value=year_min,
                max_value=year_max,
                value=min(
                    year_sold_default,
                    max(
                        int(year_built),
                        int(
                            round(
                                _numeric_median(
                                    reference_data, "YearRemodAdd", year_built
                                )
                            )
                        ),
                    ),
                ),
                key="year_remodeled",
            )
            year_sold = st.number_input(
                "Reference sale year",
                min_value=year_min,
                max_value=year_max,
                value=year_sold_default,
                key="year_sold",
                help="Used to calculate house and remodeling age.",
            )
            neighborhood = st.selectbox(
                "Neighborhood",
                neighborhoods,
                index=neighborhoods.index(
                    _mode(reference_data, "Neighborhood", neighborhoods[0])
                ),
                key="neighborhood",
            )
            house_style = st.selectbox(
                "House style",
                styles,
                index=styles.index(_mode(reference_data, "HouseStyle", styles[0])),
                key="house_style",
            )
            building_type = st.selectbox(
                "Building type",
                building_types,
                index=building_types.index(
                    _mode(reference_data, "BldgType", building_types[0])
                ),
                key="building_type",
            )

        with st.expander("Additional property details"):
            left, right = st.columns(2)
            with left:
                overall_condition = st.slider(
                    "Overall condition (1–10)",
                    min_value=1,
                    max_value=10,
                    value=int(round(_numeric_median(reference_data, "OverallCond", 5))),
                    key="overall_condition",
                )
                ms_subclass = st.selectbox(
                    "Dwelling type code",
                    subclasses,
                    index=min(
                        range(len(subclasses)),
                        key=lambda index: abs(
                            subclasses[index]
                            - _numeric_median(reference_data, "MSSubClass", 20)
                        ),
                    ),
                    key="ms_subclass",
                )
                kitchen_quality = st.selectbox(
                    "Kitchen quality",
                    kitchen_qualities,
                    index=kitchen_qualities.index(
                        _mode(reference_data, "KitchenQual", kitchen_qualities[0])
                    ),
                    key="kitchen_quality",
                )
                lot_shape = st.selectbox(
                    "Lot shape",
                    lot_shapes,
                    index=lot_shapes.index(_mode(reference_data, "LotShape", lot_shapes[0])),
                    key="lot_shape",
                )
            with right:
                garage_type = st.selectbox(
                    "Garage type",
                    garage_types,
                    index=garage_types.index(
                        _mode(reference_data, "GarageType", garage_types[0])
                    ),
                    key="garage_type",
                    help="Select None when garage capacity is zero.",
                )
                basement_quality = st.selectbox(
                    "Basement quality",
                    basement_qualities,
                    index=basement_qualities.index(
                        _mode(reference_data, "BsmtQual", basement_qualities[0])
                    ),
                    key="basement_quality",
                    help="Select None when basement area is zero.",
                )
                central_air = st.selectbox(
                    "Central air",
                    ["Y", "N"],
                    index=0,
                    key="central_air",
                )
                fireplaces = st.number_input(
                    "Fireplaces",
                    min_value=0,
                    max_value=20,
                    value=max(0, int(round(_numeric_median(reference_data, "Fireplaces", 0)))),
                    key="fireplaces",
                )

        submitted = st.form_submit_button(
            "Estimate house price", type="primary", key="predict_submit"
        )

    if submitted:
        values = {
            "overall_quality": overall_quality,
            "overall_condition": overall_condition,
            "living_area": living_area,
            "basement_area": basement_area,
            "lot_area": lot_area,
            "bedrooms": bedrooms,
            "full_bath": full_bath,
            "half_bath": half_bath,
            "basement_full_bath": int(
                round(_numeric_median(reference_data, "BsmtFullBath", 0))
            ),
            "basement_half_bath": int(
                round(_numeric_median(reference_data, "BsmtHalfBath", 0))
            ),
            "garage_capacity": garage_capacity,
            "garage_area": garage_area,
            "year_built": year_built,
            "year_remodeled": year_remodeled,
            "year_sold": year_sold,
            "fireplaces": fireplaces,
            "ms_subclass": ms_subclass,
            "neighborhood": neighborhood,
            "house_style": house_style,
            "building_type": building_type,
            "kitchen_quality": kitchen_quality,
            "lot_shape": lot_shape,
            "central_air": central_air,
            "garage_type": garage_type,
            "basement_quality": basement_quality,
        }
        try:
            prediction_row = build_prediction_row(
                values,
                default_row,
                reference_data,
                expected_model_columns(model),
            )
            prediction = float(model.predict(prediction_row)[0])
            if not np.isfinite(prediction):
                raise ValueError("The model returned a non-finite price estimate.")
        except (ValueError, TypeError, KeyError) as error:
            st.error(f"Please review the property details: {error}")
            return

        st.success(f"Estimated value: **${prediction:,.0f} USD**")
        st.caption(
            "This is a model estimate for the entered characteristics. "
            "Unentered features use training-data medians/modes."
        )
        if "prediction_history" not in st.session_state:
            st.session_state["prediction_history"] = []
        st.session_state["prediction_history"].append(
            {
                "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "neighborhood": neighborhood,
                "living_area_sq_ft": living_area,
                "overall_quality": overall_quality,
                "estimated_price_usd": prediction,
            }
        )

    history = st.session_state.get("prediction_history", [])
    if history:
        st.markdown("#### This session's prediction history")
        st.dataframe(pd.DataFrame(history), width="stretch", hide_index=True)


def _render_overview(report: dict[str, Any]) -> None:
    selection = report["model_selection"]
    dataset = report["dataset"]
    st.title("EstateIQ")
    st.subheader("Intelligent Property Valuation System")
    st.write(
        "Estimate a home's sale price from its physical characteristics using "
        "the project's fitted Ames Housing regression pipeline."
    )
    columns = st.columns(2)
    columns[0].metric("Labeled training homes", f"{dataset['rows']:,}")
    algorithm_label = {
        "HistGradientBoosting": "Histogram-based gradient boosting"
    }.get(selection["selected_model"], selection["selected_model"])
    with columns[1].container(border=True):
        st.caption("Selected algorithm")
        st.markdown(f"#### {algorithm_label}")
    st.caption(f"The fitted pipeline accepts {dataset['predictor_count']} raw predictors.")
    st.markdown("### How the estimate is produced")
    st.write(
        "The saved model receives the entered property features, applies its "
        "training-fitted imputers, feature engineering, one-hot encoding, "
        "scaling, and log-target regression, then converts the estimate back "
        "to the original sale-price scale."
    )
    st.info(
        "Unentered model features use labeled-training medians or modes. "
        "Evaluation currently has CV diagnostics but no untouched final "
        "holdout, so estimates should be treated cautiously."
    )
    st.caption(
        "The estimate is not an official appraisal, offer, or property valuation."
    )


def _render_insights(report: dict[str, Any]) -> None:
    st.title("Model insights")
    if MODEL_COMPARISON_PATH.is_file():
        comparison = pd.read_csv(MODEL_COMPARISON_PATH)
        st.subheader("Phase 4 model comparison")
        figure_path = PROJECT_ROOT / "reports" / "figures" / "model_comparison.png"
        if figure_path.is_file():
            st.image(str(figure_path), caption="Baseline CV and holdout comparison")
        st.dataframe(
            comparison[
                [
                    "model",
                    "cv_rmse_mean",
                    "validation_rmse",
                    "validation_mae",
                    "validation_r2",
                    "selected_by_validation_rmse",
                ]
            ],
            width="stretch",
            hide_index=True,
        )

    st.subheader("Cross-validated prediction diagnostics")
    st.caption(
        "Out-of-fold diagnostics from tuning CV, not an untouched final test. "
        "The same labeled data informed hyperparameter selection."
    )
    figure_columns = st.columns(2)
    figure_names = [
        ("actual_vs_predicted.png", "Actual vs predicted"),
        ("residual_distribution.png", "Residual distribution"),
        ("residuals_vs_predicted.png", "Residuals vs predicted"),
        ("error_distribution.png", "Absolute error distribution"),
        ("feature_importance.png", "Training-set permutation importance"),
    ]
    for index, (filename, caption) in enumerate(figure_names):
        path = PROJECT_ROOT / "reports" / "figures" / filename
        if path.is_file():
            with figure_columns[index % 2]:
                st.image(str(path), caption=caption, width="stretch")
        else:
            st.warning(f"Figure not available: {filename}")

    if FEATURE_IMPORTANCE_PATH.is_file():
        importance = pd.read_csv(FEATURE_IMPORTANCE_PATH)
        st.subheader("Measured feature importance")
        st.caption(
            "Permutation importance was measured on the same labeled training "
            "rows used to fit the selected model; it is descriptive, not "
            "independent validation."
        )
        st.dataframe(importance.head(20), width="stretch", hide_index=True)


def _render_model_information(report: dict[str, Any]) -> None:
    st.title("Model information and limitations")
    selection = report["model_selection"]
    dataset = report["dataset"]
    cv_result = report["tuned_cross_validation"]
    holdout = report["final_holdout_evaluation"]
    st.markdown(f"**Selected algorithm:** {selection['selected_model']}")
    st.markdown(f"**Training source:** {dataset['source']}")
    st.markdown(
        f"**Data:** {dataset['rows']:,} labeled homes; "
        f"{dataset['predictor_count']} predictors."
    )
    st.markdown("**Selected parameters:**")
    st.json(selection["best_parameters"])
    st.markdown("**Cross-validated development metrics (not final test):**")
    metric_columns = st.columns(4)
    metric_columns[0].metric("MAE", f"${cv_result['metrics_on_out_of_fold_predictions']['mae']:,.0f}")
    metric_columns[1].metric("RMSE", f"${cv_result['metrics_on_out_of_fold_predictions']['rmse']:,.0f}")
    metric_columns[2].metric("R²", f"{cv_result['metrics_on_out_of_fold_predictions']['r2']:.3f}")
    metric_columns[3].metric("RMSLE", f"{cv_result['metrics_on_out_of_fold_predictions']['rmsle']:.3f}")
    st.warning(
        f"Final holdout: {holdout['status']}. "
        "No final test metrics are available. Kaggle test.csv was not used."
    )
    st.markdown("**Limitations**")
    st.write(
        "- Hyperparameter search and CV diagnostics used the same labeled data; "
        "their scores may be optimistic.\n"
        "- There is no independent labeled holdout, and no Kaggle test labels "
        "are available for scoring.\n"
        "- Form values not entered by the user use training medians/modes.\n"
        "- Ames homes and historical sale prices may not represent current "
        "markets or other regions.\n"
        "- This estimate is not an official appraisal or financial advice."
    )


def main() -> None:
    """Render the application and provide explicit loading/error states."""
    st.set_page_config(
        page_title="EstateIQ | Intelligence Behind Every Property Value",
        page_icon="H",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .stApp { background: #f5f7fb; color: #172033; }
        [data-testid="stSidebar"] { background: #101a2d; }
        [data-testid="stSidebar"] * { color: #eef4ff; }
        div[data-testid="stMetric"] {
            background: #ffffff; border: 1px solid #e4e9f1;
            padding: 1rem; border-radius: 0.8rem;
        }
        .block-container { padding-top: 2rem; max-width: 1440px; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    try:
        model = load_saved_model()
        reference_data, data_source = load_reference_data()
        report = load_evaluation_report()
        columns = expected_model_columns(model)
        default_row = make_default_row(reference_data, columns)
    except (FileNotFoundError, ValueError, ImportError, OSError) as error:
        st.error(f"Application resources could not be loaded: {error}")
        st.info(
            "Use the project virtual environment and ensure the tuned model, "
            "evaluation report, and labeled training source are present."
        )
        st.stop()
        return

    st.sidebar.title("EstateIQ")
    st.sidebar.caption("Intelligent Property Valuation System")
    section = st.sidebar.radio(
        "Navigate",
        ["Overview", "Predict", "Insights", "Model information"],
        key="navigation",
    )
    st.sidebar.caption(f"Reference data source: {data_source}")

    if section == "Overview":
        _render_overview(report)
    elif section == "Predict":
        st.title("Property price estimate")
        _render_prediction_form(model, reference_data, default_row)
    elif section == "Insights":
        _render_insights(report)
    else:
        _render_model_information(report)

    st.divider()
    st.caption(
        "Disclaimer: Predictions are estimates from a machine-learning model "
        "and are not official property valuations."
    )


if __name__ == "__main__":
    main()

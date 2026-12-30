"""Single source of truth for multi-country house price models and schemas.

Preserves the existing US Ames Housing pipeline untouched while enabling
independent datasets, preprocessing pipelines, models, and dynamic UI schemas
for every supported country.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
COUNTRIES_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "countries"
COUNTRIES_MODELS_DIR = PROJECT_ROOT / "models" / "countries"
COUNTRIES_RESULTS_DIR = PROJECT_ROOT / "reports" / "results" / "countries"


@dataclass(frozen=True)
class FieldSpec:
    name: str
    label: str
    kind: str  # "number" | "select" | "range"
    group: str
    group_title: str
    group_description: str
    required: bool = True
    min_value: float | None = None
    max_value: float | None = None
    step: float | None = 1.0
    integer_only: bool = True
    is_area: bool = False
    options_key: str | None = None
    hint: str | None = None
    low_label: str | None = None
    high_label: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CountryConfig:
    code: str
    name: str
    flag: str
    currency_code: str
    currency_symbol: str
    locale: str
    market_scope: str
    native_area_unit: str | None  # "sqft" | "sqm" | None (if dataset has no area)
    supported_area_units: tuple[str, ...]
    model_path: str | None
    evaluation_path: str | None
    dataset_source: str | None
    dataset_url: str | None
    dataset_license: str | None
    limitation_note: str
    unavailable_reason: str | None = None
    price_multiplier_to_currency: float = 1.0
    fields: tuple[FieldSpec, ...] = field(default_factory=tuple)

    def model_file(self) -> Path | None:
        return PROJECT_ROOT / self.model_path if self.model_path else None

    def evaluation_file(self) -> Path | None:
        return PROJECT_ROOT / self.evaluation_path if self.evaluation_path else None

    def is_model_available(self) -> bool:
        model_file = self.model_file()
        eval_file = self.evaluation_file()
        return bool(
            model_file is not None
            and eval_file is not None
            and model_file.is_file()
            and eval_file.is_file()
        )


COUNTRY_CONFIGS: dict[str, CountryConfig] = {
    "US": CountryConfig(
        code="US",
        name="United States",
        flag="🇺🇸",
        currency_code="USD",
        currency_symbol="$",
        locale="en-US",
        market_scope="Ames, Iowa",
        native_area_unit="sqft",
        supported_area_units=("sqft",),
        model_path="models/tuned_best_model.joblib",
        evaluation_path="reports/results/final_evaluation.json",
        dataset_source="OpenML 42165 checksum-verified Kaggle Ames Housing training mirror",
        dataset_url="https://www.openml.org/d/42165",
        dataset_license="Public benchmark dataset (Ames Housing, Dean De Cock)",
        limitation_note=(
            "Historical Ames, Iowa residential sales (2006–2010). Does not represent "
            "other U.S. cities or current-market price adjustments. All 1,460 labeled "
            "rows participated in development/CV, so no untouched final holdout remains."
        ),
    ),
    "SG": CountryConfig(
        code="SG",
        name="Singapore",
        flag="🇸🇬",
        currency_code="SGD",
        currency_symbol="S$",
        locale="en-SG",
        market_scope="Singapore (HDB Resale Flats)",
        native_area_unit="sqm",
        supported_area_units=("sqm", "sqft"),
        model_path="models/countries/SG/best_model.joblib",
        evaluation_path="reports/results/countries/SG/evaluation.json",
        dataset_source="Singapore Housing & Development Board (HDB) via data.gov.sg",
        dataset_url="https://data.gov.sg/datasets/d_8b84c4ee58e3cfc0ece0d773c8ca6abc/view",
        dataset_license="Singapore Open Data Licence",
        limitation_note=(
            "Covers public HDB resale flat transactions registered on data.gov.sg. "
            "Does not cover private condominiums, landed houses, or new BTO launches."
        ),
        fields=(
            FieldSpec(
                name="town",
                label="HDB town",
                kind="select",
                group="location",
                group_title="A. Location & flat profile",
                group_description="Town, flat type, and model",
                options_key="towns",
            ),
            FieldSpec(
                name="flat_type",
                label="Flat type",
                kind="select",
                group="location",
                group_title="A. Location & flat profile",
                group_description="Town, flat type, and model",
                options_key="flat_types",
            ),
            FieldSpec(
                name="flat_model",
                label="Flat model",
                kind="select",
                group="location",
                group_title="A. Location & flat profile",
                group_description="Town, flat type, and model",
                options_key="flat_models",
            ),
            FieldSpec(
                name="floor_area_sqm",
                label="Floor area",
                kind="number",
                group="size",
                group_title="B. Floor area, level & lease",
                group_description="Unit dimensions, storey level, and remaining lease",
                min_value=20,
                max_value=350,
                step=0.5,
                integer_only=False,
                is_area=True,
                hint="Switch between square metres and square feet above",
            ),
            FieldSpec(
                name="storey_midpoint",
                label="Approximate storey level",
                kind="number",
                group="size",
                group_title="B. Floor area, level & lease",
                group_description="Unit dimensions, storey level, and remaining lease",
                min_value=1,
                max_value=51,
                step=1,
                integer_only=True,
                hint="Midpoint of floor range (e.g., 8 for floors 07 to 09)",
            ),
            FieldSpec(
                name="lease_commence_date",
                label="Lease commence year",
                kind="number",
                group="size",
                group_title="B. Floor area, level & lease",
                group_description="Unit dimensions, storey level, and remaining lease",
                min_value=1966,
                max_value=2025,
                step=1,
                integer_only=True,
            ),
            FieldSpec(
                name="sale_year",
                label="Reference transaction year",
                kind="number",
                group="size",
                group_title="B. Floor area, level & lease",
                group_description="Unit dimensions, storey level, and remaining lease",
                min_value=2017,
                max_value=2027,
                step=1,
                integer_only=True,
            ),
            FieldSpec(
                name="sale_month",
                label="Transaction month",
                kind="number",
                group="size",
                group_title="B. Floor area, level & lease",
                group_description="Unit dimensions, storey level, and remaining lease",
                min_value=1,
                max_value=12,
                step=1,
                integer_only=True,
            ),
        ),
    ),
    "FR": CountryConfig(
        code="FR",
        name="France",
        flag="🇫🇷",
        currency_code="EUR",
        currency_symbol="€",
        locale="fr-FR",
        market_scope="Paris, Lyon, Bordeaux & Toulouse (DVF 2024)",
        native_area_unit="sqm",
        supported_area_units=("sqm",),
        model_path="models/countries/FR/best_model.joblib",
        evaluation_path="reports/results/countries/FR/evaluation.json",
        dataset_source="French DGFiP DVF (Demandes de valeurs foncières) 2024 — Depts 75, 69, 33, 31",
        dataset_url="https://www.data.gouv.fr/fr/datasets/demandes-de-valeurs-foncieres-geolocalisees/",
        dataset_license="Etalab Open Licence 2.0",
        limitation_note=(
            "Covers 2024 residential sales in departments 75 (Paris), 69 (Rhône/Lyon), "
            "33 (Gironde/Bordeaux), and 31 (Haute-Garonne/Toulouse). DVF excludes "
            "interior condition, floor number, and energy class (DPE)."
        ),
        fields=(
            FieldSpec(
                name="code_departement",
                label="Department",
                kind="select",
                group="location",
                group_title="A. Location & property type",
                group_description="Department, postcode area, and dwelling type",
                options_key="departments",
            ),
            FieldSpec(
                name="nom_commune",
                label="Commune / arrondissement",
                kind="select",
                group="location",
                group_title="A. Location & property type",
                group_description="Department, postcode area, and dwelling type",
                options_key="communes",
            ),
            FieldSpec(
                name="type_local",
                label="Property type",
                kind="select",
                group="location",
                group_title="A. Location & property type",
                group_description="Department, postcode area, and dwelling type",
                options_key="property_types",
            ),
            FieldSpec(
                name="surface_reelle_bati",
                label="Living area",
                kind="number",
                group="details",
                group_title="B. Dimensions & rooms",
                group_description="Floor area, land area, rooms, and transaction month",
                min_value=10,
                max_value=1000,
                step=1,
                integer_only=False,
                is_area=True,
                hint="Square metres (surface réelle bâtie)",
            ),
            FieldSpec(
                name="nombre_pieces_principales",
                label="Main rooms (pièces)",
                kind="number",
                group="details",
                group_title="B. Dimensions & rooms",
                group_description="Floor area, land area, rooms, and transaction month",
                min_value=1,
                max_value=20,
                step=1,
                integer_only=True,
            ),
            FieldSpec(
                name="surface_terrain",
                label="Land / plot area",
                kind="number",
                group="details",
                group_title="B. Dimensions & rooms",
                group_description="Floor area, land area, rooms, and transaction month",
                min_value=0,
                max_value=50000,
                step=1,
                integer_only=False,
                is_area=True,
                hint="Square metres; 0 for apartments without private land",
            ),
            FieldSpec(
                name="sale_month",
                label="Transaction month (2024)",
                kind="number",
                group="details",
                group_title="B. Dimensions & rooms",
                group_description="Floor area, land area, rooms, and transaction month",
                min_value=1,
                max_value=12,
                step=1,
                integer_only=True,
            ),
        ),
    ),
    "GB": CountryConfig(
        code="GB",
        name="United Kingdom",
        flag="🇬🇧",
        currency_code="GBP",
        currency_symbol="£",
        locale="en-GB",
        market_scope="England & Wales (HM Land Registry PPD)",
        native_area_unit=None,
        supported_area_units=("sqft", "sqm"),
        model_path="models/countries/GB/best_model.joblib",
        evaluation_path="reports/results/countries/GB/evaluation.json",
        dataset_source="UK HM Land Registry Price Paid Data (Monthly Update)",
        dataset_url="https://www.gov.uk/government/statistical-data-sets/price-paid-data-downloads",
        dataset_license="Open Government Licence v3.0",
        limitation_note=(
            "Official England & Wales transaction prices only. HM Land Registry PPD "
            "does NOT record floor area, bedroom count, or bathrooms — so estimates "
            "reflect location, property type, tenure, and new-build status only. "
            "Scotland and Northern Ireland are not included."
        ),
        fields=(
            FieldSpec(
                name="county",
                label="County / unitary authority",
                kind="select",
                group="location",
                group_title="A. Location",
                group_description="County and postcode area in England & Wales",
                options_key="counties",
            ),
            FieldSpec(
                name="postcode_area",
                label="Postcode area",
                kind="select",
                group="location",
                group_title="A. Location",
                group_description="County and postcode area in England & Wales",
                options_key="postcode_areas",
                hint="Leading letter prefix (e.g., SW, M, BS, B)",
            ),
            FieldSpec(
                name="property_type",
                label="Property type",
                kind="select",
                group="details",
                group_title="B. Property characteristics",
                group_description="Dwelling type, tenure, and build status",
                options_key="property_types",
            ),
            FieldSpec(
                name="duration",
                label="Tenure",
                kind="select",
                group="details",
                group_title="B. Property characteristics",
                group_description="Dwelling type, tenure, and build status",
                options_key="durations",
            ),
            FieldSpec(
                name="old_new",
                label="Build status",
                kind="select",
                group="details",
                group_title="B. Property characteristics",
                group_description="Dwelling type, tenure, and build status",
                options_key="old_new_options",
            ),
            FieldSpec(
                name="sale_year",
                label="Reference transaction year",
                kind="number",
                group="details",
                group_title="B. Property characteristics",
                group_description="Dwelling type, tenure, and build status",
                min_value=1995,
                max_value=2027,
                step=1,
                integer_only=True,
            ),
        ),
    ),
    "AU": CountryConfig(
        code="AU",
        name="Australia",
        flag="🇦🇺",
        currency_code="AUD",
        currency_symbol="A$",
        locale="en-AU",
        market_scope="Melbourne, Victoria",
        native_area_unit="sqm",
        supported_area_units=("sqm",),
        model_path="models/countries/AU/best_model.joblib",
        evaluation_path="reports/results/countries/AU/evaluation.json",
        dataset_source="Melbourne Housing Snapshot (Domain.com.au weekly auction results)",
        dataset_url="https://www.kaggle.com/datasets/dansbecker/melbourne-housing-snapshot",
        dataset_license="CC BY-NC-SA 4.0 (original Anthony Pino compilation)",
        limitation_note=(
            "Covers historical Melbourne metropolitan auction/sale records (2016–2017). "
            "Does not represent Sydney, Brisbane, Perth, or current Australian market prices."
        ),
        fields=(
            FieldSpec(
                name="Suburb",
                label="Melbourne suburb",
                kind="select",
                group="location",
                group_title="A. Location & type",
                group_description="Suburb, region, distance from CBD, and property type",
                options_key="suburbs",
            ),
            FieldSpec(
                name="Regionname",
                label="Melbourne region",
                kind="select",
                group="location",
                group_title="A. Location & type",
                group_description="Suburb, region, distance from CBD, and property type",
                options_key="regions",
            ),
            FieldSpec(
                name="Type",
                label="Property type",
                kind="select",
                group="location",
                group_title="A. Location & type",
                group_description="Suburb, region, distance from CBD, and property type",
                options_key="property_types",
            ),
            FieldSpec(
                name="Distance",
                label="Distance from Melbourne CBD (km)",
                kind="number",
                group="location",
                group_title="A. Location & type",
                group_description="Suburb, region, distance from CBD, and property type",
                min_value=0,
                max_value=60,
                step=0.1,
                integer_only=False,
            ),
            FieldSpec(
                name="Rooms",
                label="Total rooms",
                kind="number",
                group="details",
                group_title="B. Size & layout",
                group_description="Rooms, bathrooms, parking, land/building area, and age",
                min_value=1,
                max_value=15,
                step=1,
                integer_only=True,
            ),
            FieldSpec(
                name="Bathroom",
                label="Bathrooms",
                kind="number",
                group="details",
                group_title="B. Size & layout",
                group_description="Rooms, bathrooms, parking, land/building area, and age",
                min_value=0,
                max_value=10,
                step=1,
                integer_only=True,
            ),
            FieldSpec(
                name="Car",
                label="Car spaces",
                kind="number",
                group="details",
                group_title="B. Size & layout",
                group_description="Rooms, bathrooms, parking, land/building area, and age",
                min_value=0,
                max_value=10,
                step=1,
                integer_only=True,
            ),
            FieldSpec(
                name="Landsize",
                label="Land size",
                kind="number",
                group="details",
                group_title="B. Size & layout",
                group_description="Rooms, bathrooms, parking, land/building area, and age",
                min_value=0,
                max_value=50000,
                step=1,
                integer_only=False,
                is_area=True,
                hint="Square metres",
            ),
            FieldSpec(
                name="BuildingArea",
                label="Building area",
                kind="number",
                group="details",
                group_title="B. Size & layout",
                group_description="Rooms, bathrooms, parking, land/building area, and age",
                min_value=10,
                max_value=5000,
                step=1,
                integer_only=False,
                is_area=True,
                hint="Square metres",
            ),
            FieldSpec(
                name="YearBuilt",
                label="Year built",
                kind="number",
                group="details",
                group_title="B. Size & layout",
                group_description="Rooms, bathrooms, parking, land/building area, and age",
                min_value=1830,
                max_value=2026,
                step=1,
                integer_only=True,
            ),
        ),
    ),
    "IN": CountryConfig(
        code="IN",
        name="India",
        flag="🇮🇳",
        currency_code="INR",
        currency_symbol="₹",
        locale="en-IN",
        market_scope="Bengaluru, Karnataka",
        native_area_unit="sqft",
        supported_area_units=("sqft", "sqm"),
        model_path="models/countries/IN/best_model.joblib",
        evaluation_path="reports/results/countries/IN/evaluation.json",
        dataset_source="Bengaluru House Price Dataset (public research/Kaggle mirror)",
        dataset_url="https://www.kaggle.com/datasets/amitabhajoy/bengaluru-house-price-data",
        dataset_license="Public educational/research mirror (listing-derived)",
        limitation_note=(
            "Covers Bengaluru listings only (converted from INR Lakhs to full INR). "
            "Listing prices are asking prices, not government-registered sale deeds, "
            "and do not represent Mumbai, Delhi, Hyderabad, or other Indian cities."
        ),
        price_multiplier_to_currency=100_000.0,
        fields=(
            FieldSpec(
                name="location",
                label="Bengaluru locality",
                kind="select",
                group="location",
                group_title="A. Location & area type",
                group_description="Locality and reported area classification",
                options_key="locations",
            ),
            FieldSpec(
                name="area_type",
                label="Area type",
                kind="select",
                group="location",
                group_title="A. Location & area type",
                group_description="Locality and reported area classification",
                options_key="area_types",
            ),
            FieldSpec(
                name="total_sqft",
                label="Total area",
                kind="number",
                group="details",
                group_title="B. Configuration & size",
                group_description="Total area, BHK bedrooms, bathrooms, and balconies",
                min_value=200,
                max_value=30000,
                step=10,
                integer_only=False,
                is_area=True,
                hint="Switch between square feet and square metres above",
            ),
            FieldSpec(
                name="bhk",
                label="Bedrooms (BHK)",
                kind="number",
                group="details",
                group_title="B. Configuration & size",
                group_description="Total area, BHK bedrooms, bathrooms, and balconies",
                min_value=1,
                max_value=16,
                step=1,
                integer_only=True,
            ),
            FieldSpec(
                name="bath",
                label="Bathrooms",
                kind="number",
                group="details",
                group_title="B. Configuration & size",
                group_description="Total area, BHK bedrooms, bathrooms, and balconies",
                min_value=1,
                max_value=16,
                step=1,
                integer_only=True,
            ),
            FieldSpec(
                name="balcony",
                label="Balconies",
                kind="number",
                group="details",
                group_title="B. Configuration & size",
                group_description="Total area, BHK bedrooms, bathrooms, and balconies",
                min_value=0,
                max_value=6,
                step=1,
                integer_only=True,
            ),
        ),
    ),
    "AE": CountryConfig(
        code="AE",
        name="United Arab Emirates",
        flag="🇦🇪",
        currency_code="AED",
        currency_symbol="د.إ",
        locale="en-AE",
        market_scope="Dubai (DLD Registered Sales)",
        native_area_unit="sqm",
        supported_area_units=("sqm", "sqft"),
        model_path="models/countries/AE/best_model.joblib",
        evaluation_path="reports/results/countries/AE/evaluation.json",
        dataset_source="Dubai Land Department (DLD) Sales Transactions via Dubai Pulse",
        dataset_url="https://huggingface.co/datasets/dubairealestatedata/dubai-real-estate-sales-transactions",
        dataset_license="Dubai Open Data Licence",
        limitation_note=(
            "Covers Dubai Land Department registered residential sales (2024–2026 "
            "complete Unit/Villa records, quality_flags = 0). Does not represent "
            "Abu Dhabi, Sharjah, or other Emirates."
        ),
        fields=(
            FieldSpec(
                name="area_name_en",
                label="Dubai area / community",
                kind="select",
                group="location",
                group_title="A. Location & registration",
                group_description="Community, property type, and completion status",
                options_key="areas",
            ),
            FieldSpec(
                name="property_type_label",
                label="Property type",
                kind="select",
                group="location",
                group_title="A. Location & registration",
                group_description="Community, property type, and completion status",
                options_key="property_types",
            ),
            FieldSpec(
                name="reg_type_label",
                label="Registration status",
                kind="select",
                group="location",
                group_title="A. Location & registration",
                group_description="Community, property type, and completion status",
                options_key="reg_types",
                hint="Ready property vs. Off-plan purchase",
            ),
            FieldSpec(
                name="area_sqm",
                label="Built-up area",
                kind="number",
                group="details",
                group_title="B. Dimensions & features",
                group_description="Area, bedrooms, parking, and reference year",
                min_value=15,
                max_value=5000,
                step=1,
                integer_only=False,
                is_area=True,
                hint="Switch between square metres and square feet above",
            ),
            FieldSpec(
                name="rooms_bucket",
                label="Bedrooms (0 = studio)",
                kind="number",
                group="details",
                group_title="B. Dimensions & features",
                group_description="Area, bedrooms, parking, and reference year",
                min_value=0,
                max_value=10,
                step=1,
                integer_only=True,
            ),
            FieldSpec(
                name="has_parking",
                label="Dedicated parking",
                kind="select",
                group="details",
                group_title="B. Dimensions & features",
                group_description="Area, bedrooms, parking, and reference year",
                options_key="parking_options",
            ),
            FieldSpec(
                name="sale_year",
                label="Reference transaction year",
                kind="number",
                group="details",
                group_title="B. Dimensions & features",
                group_description="Area, bedrooms, parking, and reference year",
                min_value=2020,
                max_value=2027,
                step=1,
                integer_only=True,
            ),
        ),
    ),
    "CA": CountryConfig(
        code="CA",
        name="Canada",
        flag="🇨🇦",
        currency_code="CAD",
        currency_symbol="C$",
        locale="en-CA",
        market_scope="Coming soon",
        native_area_unit="sqft",
        supported_area_units=("sqft", "sqm"),
        model_path=None,
        evaluation_path=None,
        dataset_source=None,
        dataset_url=None,
        dataset_license=None,
        limitation_note="No verified open property-level transaction dataset is currently integrated.",
        unavailable_reason=(
            "Canada MLS transaction records are restricted by local real-estate boards "
            "(CREA/TRREB). No verified, open-license property-level sales CSV with floor "
            "area and bedroom features was available via direct download during this build. "
            "The multi-country registry is ready to drop in a Canadian dataset once supplied."
        ),
    ),
    "DE": CountryConfig(
        code="DE",
        name="Germany",
        flag="🇩🇪",
        currency_code="EUR",
        currency_symbol="€",
        locale="de-DE",
        market_scope="Coming soon",
        native_area_unit="sqm",
        supported_area_units=("sqm",),
        model_path=None,
        evaluation_path=None,
        dataset_source=None,
        dataset_url=None,
        dataset_license=None,
        limitation_note="No verified open property-level sales dataset is currently integrated.",
        unavailable_reason=(
            "German official property transaction records (Gutachterausschuss / Kaufpreissammlung) "
            "are generally gated or fee-based by state, and major listing portals prohibit "
            "automated redistribution. No verified open-license sales dataset was directly "
            "downloadable. The registry supports drop-in integration once a licensed CSV is added."
        ),
    ),
    "JP": CountryConfig(
        code="JP",
        name="Japan",
        flag="🇯🇵",
        currency_code="JPY",
        currency_symbol="¥",
        locale="ja-JP",
        market_scope="Coming soon",
        native_area_unit="sqm",
        supported_area_units=("sqm",),
        model_path=None,
        evaluation_path=None,
        dataset_source=None,
        dataset_url=None,
        dataset_license=None,
        limitation_note="No verified open property-level dataset is currently downloaded.",
        unavailable_reason=(
            "Japan's official MLIT Real Estate Information Library (reinfolib.mlit.go.jp) "
            "requires an API key issued through registration, and no verified direct-download "
            "mirror was available in this session. Once an exported MLIT CSV is placed under "
            "data/raw/countries/JP/, the training script and API registry can support it."
        ),
    ),
}

ORDERED_COUNTRY_CODES: tuple[str, ...] = (
    "US",
    "IN",
    "GB",
    "CA",
    "AU",
    "DE",
    "FR",
    "AE",
    "JP",
    "SG",
)

SQFT_PER_SQM = 10.763910416709722


def convert_area(value: float, from_unit: str, to_unit: str) -> float:
    if from_unit == to_unit:
        return value
    if from_unit == "sqft" and to_unit == "sqm":
        return value / SQFT_PER_SQM
    if from_unit == "sqm" and to_unit == "sqft":
        return value * SQFT_PER_SQM
    raise ValueError(f"Unsupported area conversion from {from_unit!r} to {to_unit!r}.")


def get_country_config(code: str) -> CountryConfig | None:
    return COUNTRY_CONFIGS.get(code.upper())

"""Download and load the project's public Ames housing dataset."""

from __future__ import annotations

import io
import json
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import arff
import pandas as pd

OPENML_DATASET_ID = 42165
DATASET_NAME = "house_prices"
TARGET_COLUMN = "SalePrice"
METADATA_URL = (
    f"https://www.openml.org/api/v1/json/data/{OPENML_DATASET_ID}"
)
ALLOWED_DOWNLOAD_HOSTS = {"openml.org", "www.openml.org"}


def _read_dataset(raw_data: bytes) -> pd.DataFrame:
    """Parse OpenML's ARFF bytes and validate the documented prediction target."""
    parsed_dataset = arff.load(io.StringIO(raw_data.decode("utf-8")))
    column_names = [name for name, _ in parsed_dataset["attributes"]]
    frame = pd.DataFrame(parsed_dataset["data"], columns=column_names)

    if frame.empty:
        raise ValueError("The downloaded OpenML dataset contains no rows.")
    if TARGET_COLUMN not in frame.columns:
        raise ValueError(
            f"The OpenML dataset is missing its expected target "
            f"column {TARGET_COLUMN!r}."
        )
    if frame[TARGET_COLUMN].isna().any():
        raise ValueError(f"The target column {TARGET_COLUMN!r} has missing values.")
    if not pd.api.types.is_numeric_dtype(frame[TARGET_COLUMN]):
        raise ValueError(f"The target column {TARGET_COLUMN!r} is not numeric.")

    return frame


def load_ames_housing(path: Path) -> pd.DataFrame:
    """Load and validate a previously downloaded OpenML ARFF file."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset file not found at {path}. Run scripts\\download_data.py first."
        )
    return _read_dataset(path.read_bytes())


def download_ames_housing(destination: Path) -> pd.DataFrame:
    """Fetch OpenML dataset 42165, validate it, and save the original ARFF file."""
    metadata_request = Request(
        METADATA_URL, headers={"User-Agent": "house-price-prediction-project/1.0"}
    )
    with urlopen(metadata_request, timeout=60) as response:
        metadata = json.load(response)

    description = metadata.get("data_set_description", {})
    if (
        str(description.get("id")) != str(OPENML_DATASET_ID)
        or description.get("name") != DATASET_NAME
        or description.get("default_target_attribute") != TARGET_COLUMN
    ):
        raise ValueError(
            "OpenML metadata did not match the expected dataset ID, name, and target."
        )

    download_url = description.get("url")
    parsed_url = urlparse(download_url or "")
    if (
        parsed_url.scheme != "https"
        or parsed_url.hostname not in ALLOWED_DOWNLOAD_HOSTS
        or not parsed_url.path.startswith("/data/v1/download/")
    ):
        raise ValueError("OpenML returned an unexpected dataset download URL.")

    data_request = Request(
        download_url, headers={"User-Agent": "house-price-prediction-project/1.0"}
    )
    with urlopen(data_request, timeout=120) as response:
        raw_data = response.read()

    if not raw_data:
        raise ValueError("OpenML returned an empty dataset file.")

    frame = _read_dataset(raw_data)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_name(destination.name + ".tmp")
    try:
        temporary_path.write_bytes(raw_data)
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)

    return frame

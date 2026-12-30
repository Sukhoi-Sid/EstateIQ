"""Download genuine public housing datasets for multi-country model training.

Preserves the existing US dataset (data/raw/house_prices.arff) untouched.
Writes all downloaded files under data/raw/countries/<CODE>/ and records
SHA-256 checksums and provenance metadata in data/raw/countries/manifest.json.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
COUNTRIES_DIR = PROJECT_ROOT / "data" / "raw" / "countries"
MANIFEST_PATH = COUNTRIES_DIR / "manifest.json"
HEADERS = {"User-Agent": "EstateIQ-Research/1.0"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, destination: Path, timeout: int = 120) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size > 0:
        print(f"  [cached] {destination.relative_to(PROJECT_ROOT)} ({destination.stat().st_size:,} bytes)")
        return destination
    print(f"  [downloading] {url}")
    with requests.get(url, headers=HEADERS, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        tmp = destination.with_suffix(destination.suffix + ".part")
        with tmp.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=65536):
                if chunk:
                    handle.write(chunk)
        tmp.replace(destination)
    print(f"  [saved] {destination.relative_to(PROJECT_ROOT)} ({destination.stat().st_size:,} bytes)")
    return destination


def download_singapore_hdb(destination: Path, max_rows: int = 25000) -> dict[str, Any]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size > 0:
        df = pd.read_csv(destination)
        print(f"  [cached] {destination.relative_to(PROJECT_ROOT)} ({len(df):,} rows)")
        return {"rows": len(df), "file": str(destination.relative_to(PROJECT_ROOT)), "sha256": sha256_file(destination)}

    resource_id = "d_8b84c4ee58e3cfc0ece0d773c8ca6abc"
    base_url = "https://data.gov.sg/api/action/datastore_search"
    # Sort newest first so we capture recent real HDB resale prices.
    records: list[dict[str, Any]] = []
    batch_size = 5000
    offset = 0
    while len(records) < max_rows:
        params = {
            "resource_id": resource_id,
            "limit": min(batch_size, max_rows - len(records)),
            "offset": offset,
            "sort": "month desc",
        }
        resp = None
        for attempt in range(4):
            resp = requests.get(base_url, params=params, headers=HEADERS, timeout=60)
            if resp.status_code == 429:
                wait = 3 * (attempt + 1)
                print(f"  [SG HDB] rate-limited (429), sleeping {wait}s...")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            break
        if resp is None or resp.status_code == 429:
            print("  [SG HDB] stopping early due to rate limit with collected rows.")
            break
        payload = resp.json()
        batch = payload.get("result", {}).get("records", [])
        if not batch:
            break
        records.extend(batch)
        offset += len(batch)
        print(f"  [SG HDB] fetched {len(records):,} records...")
        if len(batch) < params["limit"]:
            break
        time.sleep(1.5)

    df = pd.DataFrame.from_records(records)
    df.to_csv(destination, index=False)
    print(f"  [saved] {destination.relative_to(PROJECT_ROOT)} ({len(df):,} rows)")
    return {"rows": len(df), "file": str(destination.relative_to(PROJECT_ROOT)), "sha256": sha256_file(destination)}


def download_france_dvf(dest_dir: Path, departments: tuple[str, ...] = ("75", "69", "33", "31")) -> dict[str, Any]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    combined_path = dest_dir / "dvf_2024_selected_depts.csv"
    if combined_path.is_file() and combined_path.stat().st_size > 0:
        df = pd.read_csv(combined_path, low_memory=False)
        print(f"  [cached] {combined_path.relative_to(PROJECT_ROOT)} ({len(df):,} rows)")
        return {"rows": len(df), "file": str(combined_path.relative_to(PROJECT_ROOT)), "sha256": sha256_file(combined_path)}

    frames: list[pd.DataFrame] = []
    for dept in departments:
        url = f"https://files.data.gouv.fr/geo-dvf/latest/csv/2024/departements/{dept}.csv.gz"
        gz_path = download_file(url, dest_dir / f"dvf_2024_{dept}.csv.gz")
        with gzip.open(gz_path, "rt", encoding="utf-8") as handle:
            frame = pd.read_csv(handle, low_memory=False)
        print(f"    dept {dept}: {len(frame):,} raw rows")
        frames.append(frame)

    combined = pd.concat(frames, ignore_index=True)
    # Keep only residential sales with usable price and built area to keep disk footprint tidy.
    combined = combined[
        (combined["nature_mutation"] == "Vente")
        & (combined["type_local"].isin(["Appartement", "Maison"]))
        & (pd.to_numeric(combined["valeur_fonciere"], errors="coerce") > 10000)
        & (pd.to_numeric(combined["surface_reelle_bati"], errors="coerce") > 9)
    ].copy()
    keep_cols = [
        "id_mutation",
        "date_mutation",
        "valeur_fonciere",
        "code_postal",
        "nom_commune",
        "code_departement",
        "type_local",
        "surface_reelle_bati",
        "nombre_pieces_principales",
        "surface_terrain",
        "latitude",
        "longitude",
    ]
    combined = combined[[c for c in keep_cols if c in combined.columns]]
    combined.to_csv(combined_path, index=False)
    print(f"  [saved] {combined_path.relative_to(PROJECT_ROOT)} ({len(combined):,} filtered residential rows)")
    return {"rows": len(combined), "file": str(combined_path.relative_to(PROJECT_ROOT)), "sha256": sha256_file(combined_path)}


def main() -> None:
    COUNTRIES_DIR.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {}

    print("=== Singapore (SG, SGD) ===")
    sg_info = download_singapore_hdb(COUNTRIES_DIR / "SG" / "hdb_resale.csv", max_rows=15000)
    manifest["SG"] = {
        "source": "Singapore Housing & Development Board (HDB) via data.gov.sg",
        "url": "https://data.gov.sg/datasets/d_8b84c4ee58e3cfc0ece0d773c8ca6abc/view",
        "license": "Singapore Open Data Licence",
        "currency": "SGD",
        **sg_info,
    }

    print("\n=== France (FR, EUR) ===")
    fr_info = download_france_dvf(COUNTRIES_DIR / "FR")
    manifest["FR"] = {
        "source": "French DGFiP DVF (Demandes de valeurs foncieres) 2024 — Depts 75, 69, 33, 31",
        "url": "https://www.data.gouv.fr/fr/datasets/demandes-de-valeurs-foncieres-geolocalisees/",
        "license": "Etalab Open Licence 2.0",
        "currency": "EUR",
        **fr_info,
    }

    print("\n=== United Kingdom (GB, GBP) ===")
    gb_path = download_file(
        "http://prod.publicdata.landregistry.gov.uk.s3-website-eu-west-1.amazonaws.com/pp-monthly-update-new-version.csv",
        COUNTRIES_DIR / "GB" / "pp_monthly.csv",
    )
    manifest["GB"] = {
        "source": "UK HM Land Registry Price Paid Data (Monthly Update)",
        "url": "https://www.gov.uk/government/statistical-data-sets/price-paid-data-downloads",
        "license": "Open Government Licence v3.0",
        "currency": "GBP",
        "file": str(gb_path.relative_to(PROJECT_ROOT)),
        "sha256": sha256_file(gb_path),
    }

    print("\n=== Australia (AU, AUD) ===")
    au_path = download_file(
        "https://raw.githubusercontent.com/JDPrabasha/scikit/main/melb_data.csv",
        COUNTRIES_DIR / "AU" / "melb_data.csv",
    )
    manifest["AU"] = {
        "source": "Melbourne Housing Snapshot (Domain.com.au weekly auction results, mirrored CSV)",
        "url": "https://www.kaggle.com/datasets/dansbecker/melbourne-housing-snapshot",
        "license": "CC BY-NC-SA 4.0 (original Anthony Pino compilation)",
        "currency": "AUD",
        "file": str(au_path.relative_to(PROJECT_ROOT)),
        "sha256": sha256_file(au_path),
    }

    print("\n=== India (IN, INR) ===")
    in_path = download_file(
        "https://raw.githubusercontent.com/samruddhi4040/Bengaluru-Real-Estate-Price-Prediction-Project/main/Bengaluru_House_Data.csv",
        COUNTRIES_DIR / "IN" / "Bengaluru_House_Data.csv",
    )
    manifest["IN"] = {
        "source": "Bengaluru House Price Dataset (public research/Kaggle mirror)",
        "url": "https://www.kaggle.com/datasets/amitabhajoy/bengaluru-house-price-data",
        "license": "Public Kaggle/GitHub mirror (educational/research use; Bengaluru market only)",
        "currency": "INR",
        "file": str(in_path.relative_to(PROJECT_ROOT)),
        "sha256": sha256_file(in_path),
    }

    print("\n=== UAE (AE, AED) ===")
    ae_path = download_file(
        "https://huggingface.co/datasets/dubairealestatedata/dubai-real-estate-sales-transactions/resolve/main/dld_sales_transactions.parquet",
        COUNTRIES_DIR / "AE" / "dld_sales_transactions.parquet",
        timeout=180,
    )
    manifest["AE"] = {
        "source": "Dubai Land Department (DLD) Sales Transactions via Dubai Pulse",
        "url": "https://huggingface.co/datasets/dubairealestatedata/dubai-real-estate-sales-transactions",
        "license": "Dubai Open Data Licence",
        "currency": "AED",
        "file": str(ae_path.relative_to(PROJECT_ROOT)),
        "sha256": sha256_file(ae_path),
    }

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nManifest written to {MANIFEST_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

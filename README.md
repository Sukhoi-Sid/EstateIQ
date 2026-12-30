# EstateIQ — AI-Powered House Price Prediction Using Advanced Regression Techniques

> **Intelligence Behind Every Property Value.**
>
> *Project Title:* Predicting House Prices using Advanced Regression Techniques  
> *Organization:* Naviotech Solution  
> *Repository:* https://github.com/Sukhoi-Sid/EstateIQ

EstateIQ is a full-stack, multi-country residential property valuation platform powered by independent scikit-learn regression pipelines, a FastAPI backend service, a modern React + TypeScript web interface, and a Streamlit prototype. Every supported country runs its own dataset, feature schema, preprocessing pipeline, trained model, and native currency—without substituting currency-converted US estimates for other markets.

---

## 1. Project Overview

EstateIQ brings end-to-end supervised regression into an approachable, transparent valuation web application. Users can pick a supported country, inspect its local property schema and measurement units, enter property characteristics, generate a real ML estimate in that country's native currency, review session prediction history, and explore measured model evaluation diagnostics (MAE, RMSE, R², RMSLE, algorithm comparisons, quintile error bias, residual distributions, and permutation feature importance).

## 2. Problem Statement

Accurate residential property valuation requires accounting for location, dwelling type, living area, land size, rooms, age, and quality—all of which differ sharply across countries. Single-market models cannot generalize reliably to foreign housing markets, and naive currency conversion misleads users. EstateIQ addresses this by isolating each country's dataset, preprocessing pipeline, and trained estimator behind a unified registry and API.

## 3. Project Objectives

- Build reproducible, leakage-free regression pipelines for genuine public housing datasets.
- Keep each country's dataset, schema, preprocessing, target currency, and model strictly independent.
- Provide transparent evaluation metrics, diagnostic plots, and explicit data-limitation disclosures.
- Deliver a responsive, accessible React/TypeScript web application connected to a validated FastAPI backend.
- Mark countries lacking verified, open-license direct-download transaction datasets honestly as *Coming soon*.

## 4. Key Features

- **Six hash-routed web experiences:** Home, Property Valuation, Prediction Results, How It Works, Model Insights, and About EstateIQ.
- **True multi-country model routing:** 7 independently trained models (`US`, `SG`, `AE`, `AU`, `FR`, `IN`, `GB`) routed dynamically via `country_registry.py`; 3 markets (`CA`, `DE`, `JP`) honestly marked *Coming soon* and rejected by the backend (`HTTP 422`).
- **Dynamic country-specific input forms:** Fields, dropdowns, and measurement units (`sq ft` / `sq m` toggle where supported) adapt automatically to each country's trained schema.
- **Native currency & locale formatting:** `USD`, `SGD`, `AED`, `AUD`, `EUR`, `INR` (lakh/crore grouping), and `GBP` formatted with `Intl.NumberFormat` — zero exchange-rate conversion disguised as local valuation.
- **Accessible validation & duplicate-submission guard:** Inline field-level error messages with auto-focus, reset-to-defaults, garage/basement `None` syncing and quick-fix buttons, synchronous in-flight guard, and identical-request deduplication.
- **Session-only prediction history:** Stores up to 20 completed estimates in browser `sessionStorage` (never written to an account or server database) with inspect, edit/re-evaluate, and clear actions.
- **Interactive Model Insights:** Country switcher, **RMSE / MAE / R²** comparison toggle, full model comparison table, quintile actual-vs-predicted chart, residual distribution, top-10 permutation feature importance with `± std`, hyperparameters disclosure, and honest unavailable states.
- **Responsive editorial UI:** Warm ivory (`#f8f7f3`) and forest-green (`#244b3c`) design, keyboard-accessible mobile drawer (`Escape` / outside-click close), skip-to-content link, and architectural SVG fallback if external imagery fails to load.
- **Streamlit prototype:** Legacy local Streamlit application (`app/app.py`) retained and rebranded to EstateIQ.

## 5. Application Screenshots

Genuine screenshots captured from the running EstateIQ application (desktop `1440×900` and mobile `500×900`):

| Desktop View | Screenshot |
| --- | --- |
| Home (`#/home`) | ![EstateIQ Home Desktop](docs/screenshots/home-desktop.png) |
| Property Valuation (`#/valuation`) | ![EstateIQ Valuation Desktop](docs/screenshots/valuation-desktop.png) |
| Model Insights (`#/insights`) | ![EstateIQ Model Insights Desktop](docs/screenshots/insights-desktop.png) |
| Prediction Results (`#/results`) | ![EstateIQ Results Desktop](docs/screenshots/results-desktop.png) |

| Mobile View (`500×900`) | Screenshot |
| --- | --- |
| Home Mobile (`#/home`) | ![EstateIQ Home Mobile](docs/screenshots/home-mobile.png) |
| Valuation Mobile (`#/valuation`) | ![EstateIQ Valuation Mobile](docs/screenshots/valuation-mobile.png) |

## 6. System Architecture

```text
┌─────────────────────────────────┐      HTTP / JSON (CORS + Security Headers)      ┌────────────────────────────────────┐
│     React 19 + TypeScript       │  ◄──────────────────────────────────────────►   │            FastAPI v2.0            │
│   Vite 8 · Tailwind v4 ·        │   GET  /api/countries                           │          backend/main.py           │
│   Recharts 3 · Lucide React     │   GET  /api/health                              │                                    │
│                                 │   GET  /api/model-info?country=XX               │  Country Registry Routing          │
│   sessionStorage (client-only): │   POST /api/predict                             │  src/house_price_prediction/       │
│   • estateiq-country            │                                                 │    country_registry.py             │
│   • estateiq-prediction-        │                                                 └────────────────┬───────────────────┘
│     history-v1                  │                                                                  │
└─────────────────────────────────┘                                                                  ▼
                                                                                    ┌────────────────────────────────────┐
                                                                                    │  Independent Models & Artifacts    │
                                                                                    │  models/tuned_best_model.joblib    │
                                                                                    │  models/countries/<CC>/*.joblib    │
                                                                                    │  reports/results/**/*.json, *.csv  │
                                                                                    │  data/raw/ (train.csv / ARFF / CC) │
                                                                                    └────────────────────────────────────┘
```

## 7. Project Workflow

1. **Dataset Acquisition & Verification** — Load the verified Ames dataset (US) and download 6 open-data country datasets with SHA-256 checksums (`scripts/download_country_data.py` → `data/raw/countries/manifest.json`).
2. **Country-Specific Cleaning** — Apply domain-appropriate parsing and anomaly filtering independently per country (e.g., deduplicating France DVF multi-lot sales, parsing Bengaluru `total_sqft` ranges and `BHK`, filtering Dubai DLD to `quality_flags == 0` residential units).
3. **Train / Validation / Test Separation** — Split non-US datasets `70% / 15% / 15%` (`random_state=42`); fit all imputers, scalers, encoders, and category vocabularies strictly on the training split.
4. **Model Comparison & Selection** — Compare multiple regression estimators wrapped in `TransformedTargetRegressor` (`log1p` / `expm1`) on validation RMSE.
5. **Evaluation & Diagnostics** — Evaluate the winning model once on the untouched test split (`MAE`, `RMSE`, `R²`, `RMSLE`), compute quintile error bias, residual quantiles, and permutation importance, and serialize artifacts.
6. **API Routing & UI Rendering** — FastAPI dynamically serves schemas, metrics, and predictions; React renders country-appropriate forms, units, currency formatting, and diagnostics.

## 8. Machine Learning Methodology

- **US Pipeline (Preserved, Phases 3–5):** `AmesFeatureEngineer` maps structural absence to `"None"` vs. unknown `"Missing"`, engineers `TotalSF`, `TotalBathrooms`, `TotalPorchSF`, `HouseAge`, and `RemodeledAge`, applies training-fitted `SkewedLogTransformer` + median imputation + `StandardScaler` for numerics and `OneHotEncoder(handle_unknown="ignore")` for categoricals, and wraps the winning `HistGradientBoostingRegressor` in `TransformedTargetRegressor` (`log1p` / `expm1`).
- **Multi-Country Pipelines (`scripts/train_country_models.py`):** Each country uses its own `ColumnTransformer` (`SimpleImputer` + `StandardScaler` for numerics; `SimpleImputer(fill_value="Other / not listed")` + `OneHotEncoder(handle_unknown="ignore")` for categoricals) inside `TransformedTargetRegressor` (`log1p` / `expm1`). Category vocabularies are learned strictly from the training split.
- **No Data Leakage:** Splitting precedes all imputation, scaling, encoding, and rare-category collapsing. For non-US countries, final test metrics come strictly from an untouched 15% holdout.

## 9. Dataset Sources and Attribution

| Country | Source | License | Geographic & Temporal Scope |
| --- | --- | --- | --- |
| 🇺🇸 USA | [OpenML 42165](https://www.openml.org/d/42165) (Ames Housing Kaggle mirror) | Public benchmark dataset (Dean De Cock) | Ames, Iowa residential sales (2006–2010) |
| 🇸🇬 Singapore | [Singapore HDB via data.gov.sg](https://data.gov.sg/datasets/d_8b84c4ee58e3cfc0ece0d773c8ca6abc/view) | Singapore Open Data Licence | Public HDB resale flats (latest 15,000 rows) |
| 🇦🇪 UAE | [Dubai Land Department via Dubai Pulse / HF mirror](https://huggingface.co/datasets/dubairealestatedata/dubai-real-estate-sales-transactions) | Dubai Open Data Licence | Dubai registered residential Unit/Villa sales (2024–2026) |
| 🇦🇺 Australia | [Melbourne Housing Snapshot](https://www.kaggle.com/datasets/dansbecker/melbourne-housing-snapshot) (Domain.com.au) | CC BY-NC-SA 4.0 (Anthony Pino compilation) | Melbourne auction/sale records (2016–2017) |
| 🇫🇷 France | [DGFiP DVF 2024 via data.gouv.fr](https://www.data.gouv.fr/fr/datasets/demandes-de-valeurs-foncieres-geolocalisees/) | Etalab Open Licence 2.0 | Depts 75 (Paris), 69 (Lyon), 33 (Bordeaux), 31 (Toulouse) |
| 🇮🇳 India | [Bengaluru House Price Dataset](https://www.kaggle.com/datasets/amitabhajoy/bengaluru-house-price-data) | Public research/Kaggle mirror | Bengaluru listing/asking prices only |
| 🇬🇧 United Kingdom | [HM Land Registry Price Paid Data](https://www.gov.uk/government/statistical-data-sets/price-paid-data-downloads) | Open Government Licence v3.0 | England & Wales sales (no floor area/bedrooms) |

*Note: Raw datasets are excluded from Git via `.gitignore`.*

For additional detail, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/API.md](docs/API.md), [docs/MODEL_CARD.md](docs/MODEL_CARD.md), and [docs/SETUP.md](docs/SETUP.md).

## 10. Supported Countries and Currencies

| Code | Country | Currency | Area Units | Status |
| --- | --- | --- | --- | --- |
| `US` | United States | USD (`$`) | `sq ft` | **Live** |
| `SG` | Singapore | SGD (`S$`) | `sq m`, `sq ft` | **Live** |
| `AE` | United Arab Emirates | AED (`د.إ`) | `sq m`, `sq ft` | **Live** |
| `AU` | Australia | AUD (`A$`) | `sq m` | **Live** |
| `FR` | France | EUR (`€`) | `sq m` | **Live** |
| `IN` | India | INR (`₹`) | `sq ft`, `sq m` | **Live** |
| `GB` | United Kingdom | GBP (`£`) | Location/type/tenure only *(no area in PPD)* | **Live** |
| `CA` | Canada | CAD (`C$`) | — | Coming soon *(MLS data gated)* |
| `DE` | Germany | EUR (`€`) | — | Coming soon *(Kaufpreissammlung gated)* |
| `JP` | Japan | JPY (`¥`) | — | Coming soon *(MLIT API key required)* |

## 11. Regression Algorithms

- **US Phase 4 comparison (8 algorithms):** Linear Regression, Ridge, Lasso, ElasticNet, Decision Tree, Random Forest, Gradient Boosting, HistGradientBoosting.
- **US Phase 5 tuning (6 candidates, 3-fold CV):** ElasticNet, Lasso, Ridge, Gradient Boosting, HistGradientBoosting, Random Forest (`RandomizedSearchCV`).
- **Multi-country comparison (4 algorithms per country):** Ridge Regression, HistGradientBoosting, Random Forest, Extra Trees.

## 12. Model Evaluation Metrics and Actual Results

Metrics are reported on the **original price scale** in each country's native currency:

| Country | Rows | Selected Model | Evaluation Split | MAE | RMSE | R² | RMSLE |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| 🇺🇸 USA | 1,460 | HistGradientBoosting | 3-fold OOF *(dev diagnostic)* | $16,071 | $29,477 | **0.862** | 0.136 |
| 🇸🇬 Singapore | 15,000 | HistGradientBoosting | 15% untouched test | S$39,311 | S$57,389 | **0.938** | — |
| 🇦🇪 UAE | 40,000 | HistGradientBoosting | 15% untouched test | AED 279,648 | AED 611,748 | **0.860** | — |
| 🇦🇺 Australia | 13,573 | HistGradientBoosting | 15% untouched test | A$162,335 | A$260,216 | **0.826** | — |
| 🇫🇷 France | 35,000 | HistGradientBoosting | 15% untouched test | €81,340 | €158,043 | **0.784** | — |
| 🇮🇳 India | 12,568 | Random Forest | 15% untouched test | ₹30,76,515 | ₹79,04,961 | **0.624** | — |
| 🇬🇧 UK | 40,000 | HistGradientBoosting | 15% untouched test | £106,720 | £212,995 | **0.453** | — |

*Exact unrounded numbers, validation comparisons across all algorithms, quintile diagnostics, residual quantiles, and feature importances are served directly from `reports/results/final_evaluation.json` and `reports/results/countries/<CC>/evaluation.json`.*

## 13. Technology Stack

| Layer | Technologies |
| --- | --- |
| **Frontend** | React 19, TypeScript, Vite 8, Tailwind CSS v4, Recharts 3, Lucide React, oxlint |
| **Backend** | FastAPI 2.0 API, Uvicorn, Pydantic v2, httpx |
| **Machine Learning** | Python 3.12, scikit-learn 1.7, pandas, NumPy, pyarrow, joblib, XGBoost (optional), Matplotlib |
| **Prototype UI** | Streamlit |
| **Utilities & Docs** | `requests`, `liac-arff`, `python-docx` |
| **Testing** | Python `unittest` (28 tests), `tsc -b`, `oxlint`, `vite build`, `npm audit` |

## 14. Complete Project Folder Structure

```text
house_price_prediction/
├── .env.example                     # Root backend environment template
├── .gitignore                       # Excludes venvs, caches, .env, raw data, models, dist
├── main.py                          # Kaggle dataset inspection entry point
├── requirements.txt                 # Verified Python dependencies
├── README.md                        # Project documentation
├── .streamlit/config.toml           # Streamlit theme configuration
├── app/
│   └── app.py                       # Streamlit UI + shared US Ames validation/row helpers
├── backend/
│   ├── __init__.py
│   └── main.py                      # Multi-country FastAPI service (v2.0.0)
├── config/                          # Reserved for configuration files
├── data/
│   ├── raw/                         # Local raw datasets (ignored by Git)
│   │   ├── house_prices.arff        # Verified OpenML 42165 US Ames mirror
│   │   └── countries/<CC>/          # Downloaded country datasets + manifest.json
│   └── processed/                   # Reserved for processed outputs
├── frontend/
│   ├── .env.example                 # Frontend API base URL template
│   ├── index.html                   # EstateIQ HTML shell & fonts
│   ├── package.json                 # estateiq-frontend scripts & deps
│   ├── vite.config.ts               # Vite + React + Tailwind v4
│   ├── public/house-mark.svg        # Brand favicon
│   └── src/
│       ├── App.tsx                  # Hash router, registry loader, state & history
│       ├── ModelInsights.tsx        # Lazy-loaded country diagnostics & charts
│       ├── api.ts                   # Typed HTTP client with timeout & error parsing
│       ├── amesLabels.ts            # Human-readable labels for all country schemas
│       ├── countrySupport.ts        # Country metadata, currency & area conversion
│       ├── sessionHistory.ts        # Browser sessionStorage history helpers
│       ├── types.ts                 # Shared TypeScript contracts
│       ├── validation.ts            # Client-side US & dynamic country validators
│       ├── index.css / app.css      # EstateIQ design tokens & responsive styles
│       ├── components/              # SiteShell & FormFields
│       └── pages/                   # HomePage, ValuationPage, ResultsPage, HowItWorksPage, AboutPage
├── models/                          # Serialized joblib models (ignored by Git)
│   ├── tuned_best_model.joblib      # Preserved US Ames model
│   └── countries/<CC>/best_model.joblib
├── notebooks/                       # Phase 1–4 analysis notebooks
├── reports/
│   ├── figures/                     # Generated diagnostic PNG plots
│   ├── results/                     # US final_evaluation.json, model_comparison.csv, feature_importance.csv
│   │   └── countries/<CC>/evaluation.json & registry_summary.json
│   └── final_project_report.docx    # Generated Word project report
├── scripts/
│   ├── download_data.py             # US Ames ARFF downloader
│   ├── download_country_data.py     # Multi-country open-data downloader with SHA-256 manifest
│   ├── train_country_models.py      # Multi-country training & evaluation pipeline
│   └── build_final_report.py        # Word report generator
├── src/
│   ├── train.py / evaluate.py / preprocessing.py / feature_engineering.py
│   └── house_price_prediction/
│       ├── country_registry.py      # Single source of truth for 10 countries & schemas
│       ├── data.py / data_loader.py
│       ├── feature_engineering.py
│       ├── preprocessing.py
│       ├── train.py / evaluate.py
│       └── predict.py               # Reserved placeholder module
└── tests/
    ├── test_api.py                  # US API contract & security tests
    ├── test_multicountry.py         # Multi-country registry, routing & unit conversion tests
    ├── test_data_loader.py
    ├── test_evaluate.py
    ├── test_preprocessing.py
    └── test_streamlit_app.py
```

## 15. Prerequisites

- **Windows 10/11** with PowerShell (or Command Prompt)
- **Python 3.12**
- **Node.js 20+ LTS** (verified with Node.js `v26.15.1`)
- Internet access only if downloading datasets (`download_country_data.py`) or installing packages

## 16. Installation Instructions for Windows

Open PowerShell in the project root:

```powershell
# 1. Create and activate Python virtual environment
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 2. Install frontend packages
Set-Location frontend
npm install
Copy-Item .env.example .env
Set-Location ..

# 3. Optional: create root backend env file
Copy-Item .env.example .env
```

### Model Artifact Requirements (Clean Clones)

Raw third-party datasets (`data/raw/*`) and large serialized model binaries (`models/**/*.joblib`, including a 29.65 MB baseline model) are intentionally excluded from Git via `.gitignore`. On a fresh clone:

- The **frontend builds and runs** immediately (`npm ci && npm run build`).
- The **FastAPI backend starts safely** without crashing, truthfully returning `supported_count: 0` on `GET /api/countries` and a generic `HTTP 503` on `/api/health` (without exposing server paths) until artifacts are generated locally.
- Run the commands below to download verified public datasets and regenerate all 7 trained models:

```powershell
.\.venv\Scripts\python.exe scripts\download_data.py
.\.venv\Scripts\python.exe src\train.py
.\.venv\Scripts\python.exe src\evaluate.py
.\.venv\Scripts\python.exe scripts\download_country_data.py
.\.venv\Scripts\python.exe scripts\train_country_models.py
```

Expected output locations: `models/tuned_best_model.joblib` (US) and `models/countries/<CC>/best_model.joblib` (`SG`, `AE`, `AU`, `FR`, `IN`, `GB`). Upstream dataset licensing rules remain governed by their respective providers listed in Section 9.

## 17. Environment Configuration

| Variable | File | Default | Description |
| --- | --- | --- | --- |
| `VITE_API_BASE_URL` | `frontend/.env` | `http://127.0.0.1:8000` | Base URL for the EstateIQ FastAPI backend. |
| `ESTATEIQ_CORS_ORIGINS` | Backend shell / `.env` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated allowed CORS origins (`*` rejected). Legacy `HOUSEPRICE_CORS_ORIGINS` is still supported as fallback. |

Never commit `.env` files with real credentials or production URLs.

## 18. Backend Execution Commands

Terminal 1 (from project root):

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Optional Streamlit UI:

```powershell
.\.venv\Scripts\streamlit.exe run app\app.py
```

## 19. Frontend Execution Commands

Terminal 2 (from project root):

```powershell
Set-Location frontend
npm run dev -- --host 127.0.0.1 --port 5173
```

Open `http://127.0.0.1:5173/` in your browser.

## 20. API Documentation and Endpoints

Interactive OpenAPI docs are available locally at `http://127.0.0.1:8000/docs`.

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Health check returning `status`, `model_loaded`, `selected_model`, `available_countries`, and `supported_count`. |
| `GET` | `/api/countries` | Registry of all 10 countries with live availability, currencies, units, dataset metadata, metrics summaries, and limitations. |
| `GET` | `/api/model-info?country=US` | Real dataset metadata, metrics, model comparisons, diagnostics, feature importance, `form_schema`, `form_options`, and `form_defaults`. Returns `404` for *Coming soon* markets. |
| `POST` | `/api/predict` | Accepts `{ "country_code": "SG", "area_unit": "sqm", "features": { ... } }` (plus legacy flat US payloads). Returns native-currency prediction, model name, market scope, metrics summary, and disclaimer. Rejects unavailable countries with `422`. |

## 21. Testing Instructions

```powershell
# All Python unit, ML, API, multi-country, and Streamlit tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v

# Frontend TypeScript check, lint, production build & dependency audit
npm --prefix frontend run typecheck
npm --prefix frontend run lint
npm --prefix frontend run build
npm --prefix frontend audit --omit=dev
```

## 22. Security Considerations

- **No hardcoded secrets or API keys:** All configuration uses safe local templates (`.env.example`, `frontend/.env.example`).
- **Strict CORS policy:** Explicit origin allowlist only; wildcard `*` origins raise a configuration error.
- **Defensive HTTP headers:** FastAPI middleware attaches `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, and `Cache-Control: no-store` on `/api/predict`.
- **Input validation & path-traversal protection:** `country` query parameter is constrained to `^[A-Za-z]{2}$` and looked up strictly in the `COUNTRY_CONFIGS` dictionary—user input never constructs filesystem paths. Legacy US payloads use `extra="forbid"`.
- **Safe error responses:** Missing artifacts or internal exceptions return generic `503`/`500` messages; stack traces and server paths are logged server-side only.
- **Model deserialization caution:** `joblib.load()` is used strictly on trusted local model files generated by this repository's training scripts. Never load untrusted `.joblib`/`.pkl` uploads.
- **Frontend safety:** Zero `dangerouslySetInnerHTML`, `innerHTML`, `eval`, or external secret exposure; API client enforces a 20-second `AbortController` timeout and validates JSON responses.

## 23. Limitations

- **Historical & regional data scopes:** None of the models adjust for real-time market inflation or represent entire nations beyond their dataset coverage (e.g., Ames IA for US, Bengaluru for IN, Melbourne for AU, 4 French departments for FR, Dubai for AE, HDB flats for SG).
- **UK PPD feature limitation:** Official HM Land Registry data omits floor area and bedroom count, limiting `R²` (`0.453`).
- **US holdout availability:** All 1,460 labeled Ames rows participated in development/CV; final holdout metrics remain honestly marked `unavailable`.
- **Unavailable markets:** Canada, Germany, and Japan remain *Coming soon* pending verified open-license transaction CSVs.
- **Not an appraisal:** Outputs are educational ML estimates, never official property valuations or lending advice.

## 24. Future Improvements

- Integrate licensed or user-supplied open datasets for **Canada, Germany, and Japan**.
- Add **property-level SHAP explanations** alongside global permutation importance.
- Add automated **Playwright/Cypress end-to-end browser tests** covering desktop, tablet, and mobile viewports.
- Expand **geographic coverage** within existing countries (e.g., multiple US/Indian/Australian cities and UK EPC floor-area joins).
- Add **time-series market indexing** and periodic retraining workflows.

## 25. Contribution Guidelines

1. Fork or branch from the main repository.
2. Add any new country strictly through `src/house_price_prediction/country_registry.py` and `scripts/train_country_models.py` with verified dataset provenance and license.
3. Never commit `.env` files, API keys, raw datasets, or unverified/synthetic metrics.
4. Run all Python tests, `typecheck`, `lint`, and `build` before submitting changes.

## 26. License Information

No repository license file is currently present in this project directory. External datasets remain governed by their respective upstream licenses listed in Section 9 (Singapore Open Data Licence, Etalab Open Licence 2.0, UK Open Government Licence v3.0, Dubai Open Data Licence, CC BY-NC-SA 4.0, etc.). Add an explicit `LICENSE` file before public redistribution.

## 27. Attribution, Acknowledgements and References

**Project Attribution:** EstateIQ (*Predicting House Prices using Advanced Regression Techniques*) — **Naviotech Solution** (`https://github.com/Sukhoi-Sid/EstateIQ`).

- Dean De Cock (2011), *Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project*
- OpenML Dataset 42165, Kaggle House Prices Competition
- Singapore Housing & Development Board (`data.gov.sg`)
- French DGFiP *Demandes de valeurs foncières* (`data.gouv.fr`)
- UK HM Land Registry Price Paid Data
- Dubai Land Department / Dubai Pulse Open Data
- Anthony Pino, *Melbourne Housing Snapshot*
- scikit-learn, FastAPI, React, Vite, Tailwind CSS, Recharts, and Lucide open-source communities

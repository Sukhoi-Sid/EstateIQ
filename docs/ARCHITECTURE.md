# EstateIQ Architecture

> **Intelligence Behind Every Property Value.**

## High-Level System Design

EstateIQ separates presentation, HTTP routing/validation, model registry configuration, and independent per-country ML pipelines:

```text
React 19 + TypeScript (Vite 8, Tailwind v4, Recharts 3)
  │  Hash-routed SPA (#/home, #/valuation, #/results, #/how-it-works, #/insights, #/about)
  │  sessionStorage: estateiq-country, estateiq-prediction-history-v1
  ▼
HTTP / JSON (CORS allowlist + defensive headers + 20s client timeout)
  ▼
FastAPI v2.0.0 (backend/main.py)
  ├─ GET  /api/health                → API & model availability summary
  ├─ GET  /api/countries             → 10-country registry status, schemas & metrics
  ├─ GET  /api/model-info?country=XX → Metrics, comparisons, diagnostics & form metadata
  └─ POST /api/predict               → Routes to independent country pipeline
  ▼
Country Registry (src/house_price_prediction/country_registry.py)
  ├─ US → models/tuned_best_model.joblib + app/app.py Ames helpers (preserved)
  ├─ SG → models/countries/SG/best_model.joblib
  ├─ AE → models/countries/AE/best_model.joblib
  ├─ AU → models/countries/AU/best_model.joblib
  ├─ FR → models/countries/FR/best_model.joblib
  ├─ IN → models/countries/IN/best_model.joblib
  ├─ GB → models/countries/GB/best_model.joblib
  └─ CA / DE / JP → marked coming_soon (rejected with HTTP 404 / 422)
```

## Key Architectural Decisions

1. **No cross-country model mixing:** Incompatible regional housing schemas are never merged into a single model. Each supported country has its own dataset, cleaning rules, train/validation/test split, preprocessing pipeline, and serialized estimator.
2. **No currency conversion fakes:** Predictions are returned strictly in each model's native currency (`USD`, `SGD`, `AED`, `AUD`, `EUR`, `INR`, `GBP`). Non-US API responses intentionally omit `prediction_usd`.
3. **Declarative dynamic forms:** Non-US countries define `FieldSpec` metadata in `country_registry.py`. The React frontend renders fields, dropdowns, validation rules, and area-unit toggles (`sq ft` ↔ `sq m`) directly from `GET /api/model-info?country=XX`.
4. **Backward compatibility:** The existing US Ames pipeline (`app/app.py`, `src/house_price_prediction/preprocessing.py`, `models/tuned_best_model.joblib`) and flat US prediction JSON schema remain preserved.
5. **Client-only session history:** Up to 20 recent estimates are stored in browser `sessionStorage` with defensive schema validation; no database or user authentication is used.

## Adding a New Country

1. Place a verified, open-license dataset under `data/raw/countries/<CC>/`.
2. Add a `CountryConfig` entry (with `fields`, `market_scope`, `currency_code`, `native_area_unit`, and license metadata) to `COUNTRY_CONFIGS` and `ORDERED_COUNTRY_CODES` in `src/house_price_prediction/country_registry.py`.
3. Add a loader function to `LOADERS` in `scripts/train_country_models.py` and run training.
4. Run `.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v` to confirm integration.

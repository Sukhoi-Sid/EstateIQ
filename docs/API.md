# EstateIQ API Reference

- **Base URL (local):** `http://127.0.0.1:8000`
- **Interactive OpenAPI docs:** `http://127.0.0.1:8000/docs`
- **API Version:** `2.0.0`

## Security Headers

All responses include:
- `X-Content-Type-Options: nosniff`
- `X-Frame-Options: DENY`
- `Referrer-Policy: strict-origin-when-cross-origin`
- `Cache-Control: no-store` (on `POST /api/predict`)

## Endpoints

### `GET /api/health`
Returns API health, US model load status, and available country codes.

```json
{
  "status": "ok",
  "model_loaded": true,
  "selected_model": "HistGradientBoosting",
  "available_countries": ["US", "IN", "GB", "AU", "FR", "AE", "SG"],
  "supported_count": 7
}
```

### `GET /api/countries`
Returns all 10 target countries with live model availability (`available` vs. `coming_soon`), currencies, units, dataset sources, licenses, headline metrics summaries, and limitation/unavailable reasons.

### `GET /api/model-info?country=US`
- Query param `country`: 2-letter ISO code (`^[A-Za-z]{2}$`, defaults to `US`).
- Returns `200` with `model`, `dataset`, `metrics`, `metrics_label`, `final_holdout`, `comparison`, `available_algorithms`, `feature_importance`, `diagnostics` (quintile means & residual quantiles), `form_schema`, `form_options`, and `form_defaults`.
- Returns `404` for *Coming soon* markets (`CA`, `DE`, `JP`) or unknown codes; `422` for malformed query parameters (e.g., `..`).

### `POST /api/predict`

#### Unified Multi-Country Payload
```json
{
  "country_code": "SG",
  "area_unit": "sqm",
  "features": {
    "town": "TAMPINES",
    "flat_type": "4 ROOM",
    "flat_model": "Model A",
    "floor_area_sqm": 93,
    "storey_midpoint": 8,
    "lease_commence_date": 1995,
    "sale_year": 2026,
    "sale_month": 12
  }
}
```

#### Response (`200 OK`)
```json
{
  "country_code": "SG",
  "country_name": "Singapore",
  "market_scope": "Singapore (HDB Resale Flats)",
  "prediction": 645831.5,
  "selected_model": "HistGradientBoosting",
  "currency": "SGD",
  "currency_symbol": "S$",
  "locale": "en-SG",
  "area_unit_used": "sqm",
  "metrics_summary": {
    "mae": 39311.0,
    "rmse": 57389.0,
    "r2": 0.938,
    "rmsle": 0.082,
    "label": "Untouched 15% held-out test set metrics"
  },
  "note": "Covers public HDB resale flat transactions registered on data.gov.sg...",
  "is_official_valuation": false
}
```

*(Note: `prediction_usd` is included **only** when `country_code` is `"US"`. Flat legacy US payloads remain accepted for backward compatibility.)*

## Error Codes

| HTTP | Meaning |
| --- | --- |
| `422` | Missing/invalid `country_code`, *Coming soon* country (`CA`, `DE`, `JP`), invalid field bounds, unlisted category, or inconsistent US garage/basement/year fields. |
| `404` | Unavailable country requested on `/api/model-info`. |
| `503` | Required local model/evaluation artifact is missing or unreadable (generic safe message, no server paths leaked). |
| `500` | Unexpected prediction error or non-finite output (logged server-side only). |

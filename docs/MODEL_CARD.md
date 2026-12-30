# EstateIQ Model Card

## Intended Use
EstateIQ provides **informational residential property price estimates** for educational, analytical, and portfolio exploration purposes. Outputs are **not** official appraisals, lending valuations, tax assessments, or purchase offers.

## Supported Models & Evaluation

| Country | Market Scope | Target Currency | Rows | Model | Evaluation Protocol | MAE | RMSE | R² |
| --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: |
| `US` | Ames, Iowa (2006–2010) | USD | 1,460 | HistGradientBoosting | 3-fold OOF *(dev diagnostic)* | $16,071 | $29,477 | 0.862 |
| `SG` | Singapore HDB resale | SGD | 15,000 | HistGradientBoosting | 15% untouched test | S$39,311 | S$57,389 | 0.938 |
| `AE` | Dubai DLD Unit/Villa (2024–2026) | AED | 40,000 | HistGradientBoosting | 15% untouched test | AED 279,648 | AED 611,748 | 0.860 |
| `AU` | Melbourne (2016–2017) | AUD | 13,573 | HistGradientBoosting | 15% untouched test | A$162,335 | A$260,216 | 0.826 |
| `FR` | DGFiP DVF 2024 (Depts 75, 69, 33, 31) | EUR | 35,000 | HistGradientBoosting | 15% untouched test | €81,340 | €158,043 | 0.784 |
| `IN` | Bengaluru listings | INR | 12,568 | Random Forest | 15% untouched test | ₹30,76,515 | ₹79,04,961 | 0.624 |
| `GB` | England & Wales PPD | GBP | 40,000 | HistGradientBoosting | 15% untouched test | £106,720 | £212,995 | 0.453 |

## Known Biases & Limitations

- **Price-tier bias:** Across tree-based models, lower-quintile properties tend to be slightly overpredicted and top-quintile luxury homes underpredicted (visible in the Model Insights quintile & residual charts).
- **US final holdout:** All 1,460 labeled Ames rows participated in training/CV/selection; Kaggle `test.csv` has no `SalePrice` labels, so no untouched US final holdout score exists.
- **UK feature gap:** Official HM Land Registry PPD excludes floor area, bedroom count, and bathrooms, capping predictive power (`R² = 0.453`).
- **India market scope:** Covers Bengaluru asking/listing prices only — not government sale deeds or other Indian metropolitan areas.
- **Historical snapshots:** None of the models adjust dynamically for live inflation, interest rates, or post-snapshot market shifts.
- **Unavailable countries (`CA`, `DE`, `JP`):** No verified open-license direct-download transaction dataset was available; no models or metrics are fabricated.

## Data Sources & Licensing
See Section 9 of [README.md](../README.md) for upstream links and licenses. Raw datasets and serialized `.joblib` model binaries are excluded from Git.

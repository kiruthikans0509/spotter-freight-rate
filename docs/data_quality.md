# Data quality audit (2025-12-15)

Inputs are the supplied CSVs at repository root (the EDA also recognizes a `data/` layout). Validation was audited as a feature-only set: `validation.csv` contains no target. Missing-value statistics are fitted on `train_test.csv` only.

| Issue | Rows affected (train / validation) | How found | Fix / handling |
|---|---:|---|---|
| Missing weight | 300 / 165 | `isna` | Equipment median learned on train, then train global median fallback; missing flag |
| Negative weight | 292 / 145 | weight < 0 | Treat as invalid/missing and equipment-median impute; retain negative flag. `abs` assumes a known sign error and conceals invalidity. |
| Weight at absolute 47,500 lb | 1,204 / 301 | `abs(weight) == 47500` | Retain and flag as suspected clipping; no defensible recovery from observed values alone. |
| Missing market index | 374 / 249 | `isna` | Train median imputation, plus missing flag. EDA checks monthly pattern; do not interpolate across the train/validation boundary. |
| Full duplicate rows | 0 / 0 | `DataFrame.duplicated` | None needed |
| Duplicate load IDs | 0 / 0 | duplicated `load_id` | None needed |
| Nonpositive distance | 0 / 0 | distance <= 0 | None needed |
| Hauls under 100 mi | 272 / 70 | distance < 100 | Keep; flag for possible nonlinear short-haul behavior. |
| Target > $10,000 | 103 / n/a | posted_rate > 10000; target exists only in train | Do not change target at EDA/cleaning stage. Compare raw, p99 RPM winsorization and row exclusion within training only; use time-based validation to choose. Never drop validation rows. |
| RPM above train p99 (3.17694) | 480 / n/a | posted_rate / positive distance > train p99 | Raw RPM median 2.14535, p95 2.73593, p99 3.17694, max 14.12529. Winsorization lowers tail without changing n; exclusion leaves 47,520 rows and median 2.14176. Avoid irreversible cleaning before model comparison. |
| Distance vs great-circle distance | 47,993 / 12,000 (threshold: absolute error > max(10 mi, 10% of haversine)) | Haversine from provided endpoint coordinates vs distance | Keep supplied distance: broad systematic positive excess is consistent with road routing vs straight-line distance, not isolated corruptions. Inspect listed largest gaps and optionally use haversine as a separate feature. |
| City coordinates vary | 0 cities | Unique lat/lon counts per city across both sets | None needed. Fort Wayne = (41.31561, -85.36206); Lexington = (36.99152, -84.99876). |
| New validation lanes | 1,461 rows / 12,000 (12.175%); 736 / 4,214 distinct lanes | Ordered pickup-delivery pairs absent from train | No cleaning fix; use time split and lane fallback/generalizable features. |
| New validation cities | 8 cities | Pickup/delivery city vocabulary comparison | No cleaning fix; retain categorical missing/unseen handling in model pipeline. |

## Reusable cleaner

`src.cleaning.FreightCleaner.fit(train)` learns weight medians and the market-index median only from training data. `transform` applies those values and adds negative, clipped, missing, and short-haul indicators. It does not change `posted_rate`. The cleaner object (including fitted statistics) can be serialized by a downstream training step; no model or target transformation is fitted here.

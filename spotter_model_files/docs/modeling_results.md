# Modeling results

## Validation design
`validation.csv` covers Nov-Dec 2025, entirely after the training period (Jan-Oct 2025), so the
final test is a forecast into the future. We validate the same way: forward-chaining folds,
training on every month before month M and testing on month M for M = Jul, Aug, Sep, Oct.
A random split would leak daily market conditions between train and test and overstate accuracy.

## Model comparison (mean over the 4 test months)
| Model | MAE ($) | MAPE | Median AE ($) | MAE, clean rows ($) | MAPE, clean rows |
|---|---|---|---|---|---|
| Naive median rate/mile by equipment x distance bucket | 135.3 | 6.13% | 59.3 | 83.8 | 3.80% |
| Linear Huber on log(rate) | 120.0 | 5.38% | 49.4 | 68.4 | 3.05% |
| LightGBM with market_index + quote_signal | 123.8 | 5.41% | 52.7 | 72.3 | 3.14% |
| **LightGBM without market_index / quote_signal (chosen)** | **102.5** | **4.48%** | **33.2** | **50.7** | **2.14%** |
| CatBoost (log target) | 117.2 | 5.10% | 40.0 | 65.6 | 2.78% |
| Blend LightGBM + CatBoost | 106.5 | 4.63% | 34.7 | 54.7 | 2.30% |

"Clean rows" excludes the ~1.4% of rows with implausible rate per mile (below $1 or above $5), which look like label noise.
RMSE is about 627-634 for every model because a few extreme rows dominate it, so it is not used to rank models.

## Final model
LightGBM, log(rate) target, Huber loss (alpha 0.1), shallow trees (15 leaves, min 100 rows per leaf), 5 seeds averaged.
Features: distance (raw, log, inverse), haversine distance and the ratio to listed distance, equipment, weight (+ missing and
negative-sign flags), pickup/delivery coordinates, day of week.

## Decisions and evidence
- **market_index and quote_signal are excluded.** Adding them raised forward-CV MAE from 102.5 to 123.8.
  market_index mostly tracks the season and its link to rate is unstable by month. quote_signal's relationship to rate per mile
  flips sign by month (see docs/quote_signal_diagnostics.md) and did not help in time-honest tests.
- **No city ID features.** City target encoding and city categoricals changed MAE by less than 0.1, so we rely on distance and
  coordinates. This also covers the 8 cities that appear only in validation.
- **Unseen-city stress test** (October rows touching 8 cities removed from training): MAE 104.9 vs 99.7 when the cities were seen.
- **Log target + Huber loss** because the rate is right-skewed and ~1.4% of rows are extreme.
- **Day of week helps slightly** (MAE 102.6 vs 105.1 without, stable across seeds).

## December chart
Only the date changes, and the model uses no date-level market features, so December predictions repeat a weekly pattern
between about $813 and $831. The chart is nearly flat by design. A real December seasonal effect cannot be learned because
the training data stops in October. State this limitation in the report.

# Quote signal and feature diagnostics

Diagnostic run: `python -m src.quote_signal_analysis` on 2025-12-15. Only `data/train_test.csv` labels are used. Validation is feature-only; the speculative Nov/Dec sign classification is not verified against labels. The small Ridge model is a diagnostic, not a final model. No predictions were written.

## Quote signal behavior

The raw within-month Spearman correlation with RPM is +0.9625, +0.9650, +0.9701, −0.9634, −0.9679, +0.9681, −0.9646, −0.0224, +0.9665, and −0.9593 for Jan through Oct. Pearson correlations are only about ±0.43–0.49 in the non-August months. Daily correlations have the same sign on every date in each strong month. The strong monthly regime transitions are exactly 2025-04-01 (+ to −), 2025-06-01 (− to +), 2025-07-01 (+ to −), and 2025-10-01 (+ to −). August is near zero and noisy: daily signs flip on Aug 2, 5, 9, 10, 12, 13, 16, 18, 27, 28, and 29. These are raw daily sample signs, not asserted causal regime boundaries.

The residual is RPM minus the median RPM for each equipment × distance bucket cell. Median daily residual correlations by month are materially smaller: Jan 0.251, Feb 0.267, Mar 0.413, Apr −0.329, May −0.370, Jun 0.447, Jul −0.353, Aug −0.011, Sep 0.444, Oct −0.419. That weakens the claim that quote signal carries a stable within-cell relationship. Per-date Spearman and Pearson correlations for RPM and residual are saved in `reports/quote_daily_correlations.csv`. Raw Pearson switches at April 1, June 1, July 1, October 1 plus August noise and a Sep 1 crossing; residual Pearson sign is much noisier (81 daily switches).

January quote deciles have mean quote signal increasing from 1.720 to 2.590 and mean RPM increasing monotonically from 1.761 to 2.681. In contrast, mean posted rate declines from $3,951 to $756. Correlations: RPM Spearman 0.9625 / Pearson 0.4467; posted-rate Spearman −0.7102; RPM residual Spearman 0.2609. Trimming RPM to its January 1st–99th percentile interval raises Spearman/Pearson to 0.9947/0.9961, so the raw relationship is not caused by a few RPM outliers. The decile curve is monotonic but nonlinear, explaining why rank correlation is much larger than Pearson. It tracks RPM much more than posted-rate dollars; the latter is confounded by haul distance. The residual association is modest.

The fixed threshold rule “monthly quote mean > 2.05 predicts positive sign” gets 9/10 months (90%) including August, whose observed month-wide correlation is near zero and whose sign is not meaningful. On the nine strong months alone it gets 9/9. In univariate leave-one-month-out logistic evaluation across those nine months, quote mean gets 9/9, quote median 8/9, quote std 2/9, market mean 5/9, market median 5/9, and market std 6/9. Leave-one-month-out here uses each month's unlabeled summary to predict its observed sign. Means are 2.068 Jan, 2.097 Feb, 2.180 Mar, 1.963 Apr, 1.913 May, 2.296 Jun, 1.923 Jul, 2.052 Aug, 2.200 Sep, 1.943 Oct.

On a deterministic random 20% holdout, a 100-iteration HistGradientBoosting feature model predicts quote signal with R² 0.839 using other non-target features and R² 0.916 after adding posted_rate and RPM. This supports a strong synthetic/engineered structure and a further target-derived relationship, but is not proof of data leakage or of how the feature was generated.

## Time-honest simple Ridge comparison

The models use distance, weight, market index, and equipment, with quote signal added for variants b/c. Variant c multiplies quote signal by the training month's label-derived sign; for an unseen test month, it predicts sign from that month’s unlabeled quote mean using 2.05. Thus c assumes a whole-month feature summary is available and is a diagnostic convenience.

| Time split | Variant | Train/test rows | MAE ($) | RMSE ($) | MAPE |
|---|---|---:|---:|---:|---:|
| Jan–Aug → Sep–Oct | a: no quote | 38,477 / 9,523 | 174.935 | 649.583 | 9.217% |
| Jan–Aug → Sep–Oct | b: raw quote | 38,477 / 9,523 | 175.634 | 649.721 | 9.288% |
| Jan–Aug → Sep–Oct | c: quote × regime sign | 38,477 / 9,523 | 174.755 | 649.483 | 9.235% |
| Jan–Jun → Jul–Aug | a: no quote | 28,806 / 9,671 | 146.065 | 631.345 | 8.140% |
| Jan–Jun → Jul–Aug | b: raw quote | 28,806 / 9,671 | 145.961 | 631.464 | 7.798% |
| Jan–Jun → Jul–Aug | c: quote × regime sign | 28,806 / 9,671 | 147.900 | 632.350 | 7.932% |

Jan–Aug learns Sep positive and Oct negative correctly from unlabeled monthly quote means (2.200 and 1.943). Jan–Jun infers July negative (1.923), but August positive (2.052), opposite the noisy negative monthly sample correlation; the near-zero August regime is inherently ambiguous. Quote variants do not materially improve later-month metrics, and c slightly worsens the second split.

## Other feature findings

Market index is mainly a date-level signal with smaller load noise: mean within-date standard deviation 0.02494, standard deviation across daily medians 0.16654, and daily-median lag-1 autocorrelation 0.92736. All dates are represented (304 train, 61 validation). Same-date median imputation handles all missing market-index values; interpolation/global fallback counts are both zero for both datasets.

Median RPM by distance bucket and equipment:

| Miles | Dry Van | Flatbed | Reefer |
|---|---:|---:|---:|
| <100 | 2.826 | 3.120 | 3.230 |
| 100–300 | 2.550 | 2.762 | 2.881 |
| 300–600 | 2.265 | 2.461 | 2.558 |
| 600–1,000 | 2.088 | 2.257 | 2.356 |
| 1,000–2,000 | 1.968 | 2.129 | 2.221 |
| 2,000+ | 1.841 | 1.990 | 2.074 |

All 103 posted rates above $10,000 are long hauls: 65 in 1,000–2,000 mi and 38 above 2,000 mi. Equipment counts are 57 Dry Van, 28 Reefer, 18 Flatbed; by month: Jan 11, Feb 3, Mar 8, Apr 7, May 10, Jun 17, Jul 14, Aug 9, Sep 12, Oct 12. No individual lane has more than two such cases.

Weight has weak association with RPM (overall Pearson 0.0745, Spearman 0.1961; per-equipment Pearson 0.0645–0.0842 and Spearman 0.2184–0.2290). Negative-row absolute weights are close to the positive-weight distribution: medians 31,821.5 vs 31,493.5 lb; 25th/75th percentiles 25,928.5/37,284.2 vs 25,922/37,063; KS statistic 0.041. Absolute value might recover magnitudes statistically, but sign remains suspect and should stay a missingness/imputation decision rather than an unflagged correction.

Supplied distance/haversine ratio median is 1.182 (p10 1.151, p90 1.238), consistent with a road-distance inflation. Correlation of that ratio with RPM is 0.122. Raw coordinate correlations with RPM are small (pickup latitude −0.033, longitude 0.055; delivery latitude −0.031, longitude 0.055). Coordinates are constant per city in this data, so they add no information beyond city identity for seen cities; they may provide geographic generalization for unseen cities, but coordinate/name mismatches merit verification before relying on them. In particular, the row group labelled Richmond has (38.09122, −76.78906), about 50 miles from central Richmond, Virginia (37.54, −77.43), though still on land; this is a questionable centroid, not a sea coordinate.

The eight validation-only city coordinates and involved row counts are: Allentown (40.01684, −73.80889), 171; Charlotte (34.65272, −81.47202), 176; Chicago (40.51200, −86.86737), 179; Jackson (32.07771, −90.92587), 193; Knoxville (36.25725, −86.02539), 170; Laredo (25.50000, −97.22681), 195; Norfolk (37.12278, −75.87106), 172; San Diego (32.00929, −116.89598), 191. In total, 1,447 validation rows involve one of these cities.

## Recommendation

**Drop quote_signal from the initial model.** It has near-zero overall Pearson association, but highly regular month-coded rank association with RPM that collapses after distance/equipment controls, predicts posted-rate dollars in the opposite direction, and barely changes time-honest Ridge metrics. The 2.05 monthly threshold is 9/10 on history but misclassifies August and provides only speculative November (mean 2.055, barely positive) / December (2.048, barely negative) signs. Reconsider only with a leakage audit and validation on additional later months; do not treat speculative November/December signs as labels.

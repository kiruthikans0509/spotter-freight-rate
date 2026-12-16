# Quote signal decision (Loom notes)

`quote_signal` is mostly a monthly sign-flipped curve of distance in January through July, September, and October. The distance correlation changes sign by month (about −0.77 to +0.79), while August is near zero. November and December are also near zero: their quote-vs-distance Spearman correlations are 0.018 and 0.011, and their fitted-curve amplitudes are only 0.084 and 0.073, compared with roughly 0.85–0.99 in the strong training months.

After subtracting the distance curve and applying its unlabeled monthly sign, the quote residual remains moderately related to the target RPM residual in strong months (Spearman about −0.40 to −0.59), but is effectively unrelated in August (−0.007). A LightGBM comparison makes the risk clear: adding that feature hurts Jan–Jun → Jul–Aug MAE from $132.70 to $165.64, and improves Jan–Aug → Sep–Oct MAE only slightly from $160.88 to $154.50. It also worsens RMSE/MAPE in the first fold. Nov/Dec do not show a clear sign or useful amplitude.

**Decision: drop quote_signal.** The later-fold gain does not offset the failed earlier fold, and the validation months do not expose an identifiable curve sign. It is not a stable signal for this assessment.

Run `python -m src.quote_distance_check` to reproduce the tables and `reports/figures/quote_signal_vs_distance.png`.

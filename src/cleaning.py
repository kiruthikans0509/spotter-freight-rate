"""Reusable train-fitted cleaning for freight load features.

Call ``fit`` on labeled development rows only, then ``transform`` on any
subsequent split. The target is never altered here; target treatment belongs
inside training folds to avoid validation leakage.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class FreightCleaner:
    """Clean known feature defects using statistics learned from train only."""

    weight_medians_: dict[str, float] = field(default_factory=dict)
    market_median_: float | None = None

    def fit(self, train: pd.DataFrame) -> "FreightCleaner":
        frame = train.copy()
        # Negative magnitudes are not safely recoverable: treat as missing.
        weight = pd.to_numeric(frame["weight"], errors="coerce")
        weight = weight.mask(weight < 0)
        frame["_weight_clean"] = weight
        global_median = float(weight.median())
        medians = frame.groupby("equipment", dropna=False)["_weight_clean"].median()
        self.weight_medians_ = {str(key): float(value) for key, value in medians.items() if pd.notna(value)}
        self.weight_medians_["__global__"] = global_median
        self.market_median_ = float(pd.to_numeric(frame["market_index"], errors="coerce").median())
        return self

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        if not self.weight_medians_ or self.market_median_ is None:
            raise RuntimeError("FreightCleaner must be fitted on training data before transform")
        out = data.copy()
        out["date"] = pd.to_datetime(out["date"], errors="coerce")
        weight = pd.to_numeric(out["weight"], errors="coerce")
        out["weight_negative_flag"] = weight.lt(0).astype("int8")
        # Observed values at either physical bound are retained and flagged.
        out["weight_clipped_flag"] = weight.abs().ge(47_500).fillna(False).astype("int8")
        weight = weight.mask(weight < 0)
        out["weight_missing_flag"] = weight.isna().astype("int8")
        equipment_median = out["equipment"].astype(str).map(self.weight_medians_)
        out["weight"] = weight.fillna(equipment_median).fillna(self.weight_medians_["__global__"])
        market = pd.to_numeric(out["market_index"], errors="coerce")
        out["market_index_missing_flag"] = market.isna().astype("int8")
        # Feature-only imputation may use contemporaneous loads within the same
        # dataset/split. It never consults posted_rate. Date medians are then
        # interpolated over the observed date sequence before train-global fallback.
        observed_date_median = market.groupby(out["date"]).median()
        same_date = out["date"].map(observed_date_median)
        needs_fill = market.isna()
        same_date_used = needs_fill & same_date.notna()
        market = market.mask(needs_fill, same_date)
        date_series = observed_date_median.reindex(pd.Index(sorted(out.date.dropna().unique())))
        interpolated_daily = date_series.interpolate(method="linear", limit_direction="both")
        date_interp = out["date"].map(interpolated_daily)
        needs_fill = market.isna()
        interpolation_used = needs_fill & date_interp.notna()
        market = market.mask(needs_fill, date_interp).fillna(self.market_median_)
        out["market_index_same_date_fallback_flag"] = same_date_used.astype("int8")
        out["market_index_interpolation_fallback_flag"] = interpolation_used.astype("int8")
        out["market_index_global_fallback_flag"] = (needs_fill & date_interp.isna()).astype("int8")
        # A date-level feature is separate from the per-load value. With partial
        # missingness, its median uses available rows; wholly missing dates use
        # the same interpolation/global fallback series.
        out["market_index_daily"] = out["date"].map(observed_date_median).fillna(out["date"].map(interpolated_daily)).fillna(self.market_median_)
        out["market_index"] = market
        distance = pd.to_numeric(out["distance"], errors="coerce")
        out["short_haul_flag"] = distance.lt(100).fillna(False).astype("int8")
        return out


def target_outlier_summary(train: pd.DataFrame) -> pd.DataFrame:
    """Compare raw, rate-per-mile-capped and target-row-filtered scenarios."""
    frame = train.copy()
    rate = pd.to_numeric(frame["posted_rate"], errors="coerce")
    distance = pd.to_numeric(frame["distance"], errors="coerce")
    rpm = rate / distance.where(distance > 0)
    cap = float(rpm.quantile(0.99))
    rows = []
    for name, values in [("raw", rpm), ("winsorize RPM at train p99", rpm.clip(upper=cap)),
                         ("exclude rows above train p99 RPM", rpm[rpm <= cap])]:
        rows.append({"strategy": name, "rows": int(values.notna().sum()), "median_rpm": float(values.median()),
                     "p95_rpm": float(values.quantile(.95)), "p99_rpm": float(values.quantile(.99)),
                     "max_rpm": float(values.max())})
    return pd.DataFrame(rows)

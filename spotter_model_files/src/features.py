"""Cleaning and feature engineering for the freight rate task.

All steps use only input columns (never the label) except `add_city_te`,
which uses training labels and must be fitted on training rows only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EQUIPMENT_MAP = {"Dry Van": 0, "Reefer": 1, "Flatbed": 2}
EARTH_RADIUS_MI = 3958.8


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return EARTH_RADIUS_MI * 2 * np.arcsin(np.sqrt(a))


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix known data-quality issues. Returns a copy."""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    # Negative weights look like sign flips (e.g. -47500), so take the absolute value.
    out["weight_was_negative"] = (out["weight"] < 0).astype(int)
    out["weight"] = out["weight"].abs()
    out["weight_missing"] = out["weight"].isna().astype(int)
    out["market_index_missing"] = out["market_index"].isna().astype(int)
    return out


def add_daily_context(df: pd.DataFrame, ref: pd.DataFrame | None = None) -> pd.DataFrame:
    """Daily market context built from input features (no labels).

    market_index and quote_signal are daily signals plus small per-load noise,
    so the per-date mean is a stable estimate. It is used to fill missing
    market_index values and to give December chart rows a market context.
    `ref` is the pool of rows used to compute daily means; by default `df` itself.
    """
    out = df.copy()
    pool = ref if ref is not None else df
    daily = pool.groupby("date").agg(
        daily_market_index=("market_index", "mean"),
        daily_quote_signal=("quote_signal", "mean"),
    )
    out = out.join(daily, on="date")
    out["market_index"] = out["market_index"].fillna(out["daily_market_index"])
    return out


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["equipment_code"] = out["equipment"].map(EQUIPMENT_MAP)
    out["hav_distance"] = haversine(out["pickup_lat"], out["pickup_lon"], out["delivery_lat"], out["delivery_lon"])
    out["distance_ratio"] = out["distance"] / out["hav_distance"]
    out["log_distance"] = np.log(out["distance"])
    out["inv_distance"] = 1.0 / out["distance"]
    out["lat_diff"] = out["delivery_lat"] - out["pickup_lat"]
    out["lon_diff"] = out["delivery_lon"] - out["pickup_lon"]
    out["dow"] = out["date"].dt.dayofweek
    out["dom"] = out["date"].dt.day
    out["is_weekend"] = (out["dow"] >= 5).astype(int)
    out["weight_per_1k"] = out["weight"] / 1000.0
    out["overweight"] = (out["weight"] > 44000).astype(int)
    return out


BASE_FEATURES = [
    "distance", "log_distance", "inv_distance", "hav_distance", "distance_ratio",
    "equipment_code", "weight", "weight_missing", "weight_was_negative",
    "market_index", "market_index_missing", "quote_signal",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "lat_diff", "lon_diff",
    "dow", "is_weekend",
]


# Final model features. market_index and quote_signal are deliberately excluded:
# in forward-in-time validation they made predictions worse (see src/validate.py).
EXCLUDED_FEATURES = ["market_index", "market_index_missing", "quote_signal"]
MODEL_FEATURES = [f for f in BASE_FEATURES if f not in EXCLUDED_FEATURES]


def prepare(df: pd.DataFrame, ref: pd.DataFrame | None = None) -> pd.DataFrame:
    return add_features(add_daily_context(clean(df), ref=ref if ref is None else clean(ref)))

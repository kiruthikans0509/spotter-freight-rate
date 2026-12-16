"""Leakage-conscious exploratory analysis for the freight rate assessment.

Run from the repository root with ``python -m src.eda``. Input paths accept
the supplied root layout or the documented data/ layout.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .cleaning import FreightCleaner, target_outlier_summary

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"


def input_path(name: str) -> Path:
    for candidate in (ROOT / "data" / name, ROOT / name):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Cannot find {name} in {ROOT} or {ROOT / 'data'}")


def haversine(lat1, lon1, lat2, lon2):
    radius = 3958.7613
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
    return 2 * radius * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def savefig(name: str) -> None:
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=160, bbox_inches="tight")
    plt.close()


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(input_path("train_test.csv"))
    val = pd.read_csv(input_path("validation.csv"))
    for d in (train, val):
        d["date"] = pd.to_datetime(d["date"], errors="coerce")
    train["rate_per_mile"] = train["posted_rate"] / train["distance"].where(train["distance"] > 0)
    train["month"] = train.date.dt.to_period("M").astype(str)
    train["week"] = train.date.dt.to_period("W").astype(str)
    train["dow"] = train.date.dt.day_name()
    val["month"] = val.date.dt.to_period("M").astype(str)
    print("=== MARKET INDEX DAILY STRUCTURE ===")
    train_daily = train.groupby("date").market_index
    train_date_median = train_daily.median()
    daily_std = train_date_median.std()
    within_std = train_daily.std().mean()
    print(f"date coverage train={train.date.nunique()} ({train.date.min().date()}..{train.date.max().date()}); validation={val.date.nunique()} ({val.date.min().date()}..{val.date.max().date()})")
    print(f"market_index mean within-date std={within_std:.6f}; between-date std of daily medians={daily_std:.6f}; ratio={within_std/daily_std:.4f}; daily median lag-1 autocorrelation={train_date_median.autocorr():.6f}")
    cleaner = FreightCleaner().fit(train)
    for label, frame in (("train", train), ("validation", val)):
        cleaned = cleaner.transform(frame)
        print(f"{label} market_index fallback counts: same-date={cleaned.market_index_same_date_fallback_flag.sum()}, interpolation={cleaned.market_index_interpolation_fallback_flag.sum()}, global={cleaned.market_index_global_fallback_flag.sum()}; missing flags={cleaned.market_index_missing_flag.sum()}")
    print("=== SHAPES / SCHEMA ===")
    print(f"train={train.shape}; validation={val.shape}")
    print("train dtypes:\n" + train.dtypes.astype(str).to_string())
    print("train missing:\n" + train.isna().sum().to_string())
    print("validation missing:\n" + val.isna().sum().to_string())
    print(f"duplicate full rows train={train.duplicated().sum()} validation={val.duplicated().sum()}")
    print(f"duplicate load_id train={train.load_id.duplicated().sum()} validation={val.load_id.duplicated().sum()}")
    print("=== ISSUE COUNTS ===")
    for label, d in (("train", train), ("validation", val)):
        print(f"{label}: missing_weight={d.weight.isna().sum()} negative_weight={(d.weight < 0).sum()} "
              f"abs_weight_47500={(d.weight.abs() == 47500).sum()} missing_market_index={d.market_index.isna().sum()} "
              f"distance_lt100={(d.distance < 100).sum()} negative_distance={(d.distance < 0).sum()}")
    print(f"target nonpositive={(train.posted_rate <= 0).sum()} target above $10000={(train.posted_rate > 10000).sum()} "
          f"max=${train.posted_rate.max():.2f}; rpm median={train.rate_per_mile.median():.4f}, max={train.rate_per_mile.max():.4f}")
    print("=== DATE RANGES / UNIQUENESS ===")
    print(f"train {train.date.min().date()}..{train.date.max().date()}; validation {val.date.min().date()}..{val.date.max().date()}")
    print(f"unique lanes train={train[['pickup','delivery']].drop_duplicates().shape[0]} validation={val[['pickup','delivery']].drop_duplicates().shape[0]}")
    train_lanes = set(zip(train.pickup, train.delivery)); val_lanes = list(zip(val.pickup, val.delivery))
    print(f"unseen validation lane rows={sum(x not in train_lanes for x in val_lanes)}/{len(val)} ({np.mean([x not in train_lanes for x in val_lanes]):.2%}); unseen unique lanes={len(set(val_lanes)-train_lanes)}/{len(set(val_lanes))}")
    cities = set(train.pickup.dropna()) | set(train.delivery.dropna())
    val_cities = set(val.pickup.dropna()) | set(val.delivery.dropna())
    print(f"unseen validation cities={sorted(val_cities-cities)}; count={len(val_cities-cities)}")
    # Audit city coordinate consistency and lane distance against great-circle distance.
    city_rows = pd.concat([train[["pickup","pickup_lat","pickup_lon"]].rename(columns={"pickup":"city","pickup_lat":"lat","pickup_lon":"lon"}),
                           train[["delivery","delivery_lat","delivery_lon"]].rename(columns={"delivery":"city","delivery_lat":"lat","delivery_lon":"lon"}),
                           val[["pickup","pickup_lat","pickup_lon"]].rename(columns={"pickup":"city","pickup_lat":"lat","pickup_lon":"lon"}),
                           val[["delivery","delivery_lat","delivery_lon"]].rename(columns={"delivery":"city","delivery_lat":"lat","delivery_lon":"lon"})])
    city_summary = city_rows.groupby("city").agg(n_lat=("lat","nunique"), n_lon=("lon","nunique"), lat=("lat","median"), lon=("lon","median"))
    print("city coordinate inconsistencies:")
    print(city_summary[(city_summary.n_lat > 1) | (city_summary.n_lon > 1)].to_string() if ((city_summary.n_lat > 1) | (city_summary.n_lon > 1)).any() else "none")
    for city in ("Fort Wayne", "Lexington"):
        print(f"city {city}: {city_summary.loc[city, ['lat','lon']].to_dict() if city in city_summary.index else 'MISSING'}")
    train["haversine"] = haversine(train.pickup_lat,train.pickup_lon,train.delivery_lat,train.delivery_lon)
    train["distance_error"] = train.distance - train.haversine
    mism = train[train.distance_error.abs() > np.maximum(10, train.haversine * .1)]
    print(f"distance vs haversine mismatches (>max(10 mi,10%)): {len(mism)}/{len(train)}; median abs delta={train.distance_error.abs().median():.2f}, p95={train.distance_error.abs().quantile(.95):.2f}")
    print("largest mismatch lanes:")
    print(mism.assign(abs_error=mism.distance_error.abs()).nlargest(10,"abs_error")[["pickup","delivery","distance","haversine","distance_error"]].to_string(index=False))
    print("=== EQUIPMENT / WEIGHT / TARGET ===")
    print("equipment counts train:\n"+train.equipment.value_counts(dropna=False).to_string())
    print("weight summary by sign and equipment:\n"+train.groupby("equipment").weight.agg(["count","median","min","max"]).to_string())
    print("negative-weight rows posted-rate median=$%.2f; nonnegative median=$%.2f" % (train.loc[train.weight<0,"posted_rate"].median(),train.loc[train.weight>=0,"posted_rate"].median()))
    print("top absolute weight values:\n"+train.weight.abs().value_counts().head(10).to_string())
    print("target outlier scenarios:\n"+target_outlier_summary(train).to_string(index=False))
    print("=== MONTHLY / WEEKLY / DOW MEANS ===")
    print(train.groupby("month")[["rate_per_mile","market_index","quote_signal"]].mean().round(4).to_string())
    print("weekly rate_per_mile:\n"+train.groupby("week").rate_per_mile.mean().round(4).to_string())
    print("day of week:\n"+train.groupby("dow")[["rate_per_mile","market_index","quote_signal"]].mean().round(4).to_string())
    # Validation has no target: report only feature distributions and chronology.
    print("=== VALIDATION FEATURE SHIFT ===")
    print("train vs validation numeric summary:")
    for col in ("market_index","quote_signal","weight","distance"):
        print(f"{col}: train median={train[col].median():.4f} mean={train[col].mean():.4f}; validation median={val[col].median():.4f} mean={val[col].mean():.4f}; missing={train[col].isna().sum()}/{val[col].isna().sum()}")
    print("equipment share train/validation:\n"+pd.concat([train.equipment.value_counts(normalize=True).rename("train"),val.equipment.value_counts(normalize=True).rename("validation")],axis=1).fillna(0).round(4).to_string())
    print("market_index by train month and validation month:\n"+pd.concat([train.groupby("month").market_index.agg(["count","median","mean"]),val.groupby("month").market_index.agg(["count","median","mean"])],keys=["train","validation"]).round(4).to_string())
    print("=== CORRELATION (FEATURES ONLY; NO VALIDATION TARGET) ===")
    for group_cols in ([],["equipment"],["month"],["equipment","month"]):
        grp=train.groupby(group_cols,dropna=False) if group_cols else [("overall",train)]
        for key,g in grp:
            print(f"{key}: n={len(g)}, market_index rho={g.market_index.corr(g.rate_per_mile,method='spearman'):.4f}, quote_signal rho={g.quote_signal.corr(g.rate_per_mile,method='spearman'):.4f}, Pearson quote={g.quote_signal.corr(g.rate_per_mile):.4f}")
    print("=== SAVED FIGURES ===")
    fig, axes=plt.subplots(2,3,figsize=(15,8))
    for ax,col,title in zip(axes.flat,["posted_rate","distance","weight","rate_per_mile","posted_rate","rate_per_mile"],["Posted rate raw","Distance","Weight","Rate per mile raw","Posted rate log1p","Rate per mile log1p"]):
        values=train[col].dropna(); values=values[values>=0] if "log1p" in title else values
        if "log1p" in title: values=np.log1p(values)
        sns.histplot(values,ax=ax,bins=50); ax.set_title(title)
    savefig("distributions.png")
    fig,axes=plt.subplots(1,2,figsize=(13,5)); sns.scatterplot(data=train,x="distance",y="posted_rate",hue="equipment",alpha=.35,s=15,ax=axes[0]); axes[0].set_ylim(0,train.posted_rate.quantile(.99)); sns.boxplot(data=train,x="equipment",y="rate_per_mile",showfliers=False,ax=axes[1]); savefig("rate_by_equipment.png")
    monthly=train.groupby("month")[["rate_per_mile","market_index","quote_signal"]].mean().reset_index().melt("month")
    fig,ax=plt.subplots(figsize=(12,5)); sns.lineplot(data=monthly,x="month",y="value",hue="variable",marker="o",ax=ax); ax.tick_params(axis="x",rotation=45); savefig("monthly_trends.png")
    for period,col in (("week","rate_per_mile"),("dow","rate_per_mile")):
        s=train.groupby(period)[col].mean(); fig,ax=plt.subplots(figsize=(12,4)); s.plot(ax=ax,marker="o"); ax.set_title(f"{col} by {period}"); ax.tick_params(axis="x",rotation=45); savefig(f"{period}_trend.png")
    print("Figures: reports/figures/distributions.png, rate_by_equipment.png, monthly_trends.png, week_trend.png, dow_trend.png")


if __name__ == "__main__":
    main()


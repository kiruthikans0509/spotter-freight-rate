"""Diagnostic-only quote_signal, market, rate-structure and feature study.

Only train_test.csv labels are accessed. Validation analysis is feature-only.
No final model is trained and this module writes no predictions.
Run: ``python -m src.quote_signal_analysis``.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split, LeaveOneOut
from sklearn.ensemble import HistGradientBoostingRegressor

from .eda import ROOT, input_path

OUT = ROOT / "reports" / "figures"
DIST_BUCKETS = [-np.inf, 100, 300, 600, 1000, 2000, np.inf]
DIST_LABELS = ["<100", "100-300", "300-600", "600-1000", "1000-2000", "2000+"]


def rho(x: pd.Series, y: pd.Series, method: str = "spearman") -> float:
    good = x.notna() & y.notna()
    return float(x[good].corr(y[good], method=method)) if good.sum() >= 8 else np.nan


def get_train() -> pd.DataFrame:
    d = pd.read_csv(input_path("train_test.csv"))
    d["date"] = pd.to_datetime(d.date)
    d["month"] = d.date.dt.to_period("M").astype(str)
    d["rate_per_mile"] = d.posted_rate / d.distance
    d["distance_bucket"] = pd.cut(d.distance, DIST_BUCKETS, labels=DIST_LABELS, right=False)
    # Cross-cell medians remove equipment-specific distance economies before
    # measuring any residual quote association.
    med = d.groupby(["equipment", "distance_bucket"], observed=True).rate_per_mile.transform("median")
    d["rpm_residual"] = d.rate_per_mile - med
    return d


def day_table(d: pd.DataFrame) -> pd.DataFrame:
    records = []
    for date, g in d.groupby("date", sort=True):
        records.append({"date": date, "n": len(g),
            "rho_rpm": rho(g.quote_signal, g.rate_per_mile),
            "pearson_rpm": rho(g.quote_signal, g.rate_per_mile, "pearson"),
            "rho_resid": rho(g.quote_signal, g.rpm_residual),
            "pearson_resid": rho(g.quote_signal, g.rpm_residual, "pearson"),
            "rho_rate": rho(g.quote_signal, g.posted_rate),
            "mean_quote": g.quote_signal.mean(), "median_quote": g.quote_signal.median(),
            "std_quote": g.quote_signal.std(), "mean_market": g.market_index.mean(),
            "median_market": g.market_index.median(), "std_market": g.market_index.std()})
    return pd.DataFrame(records)


def ridge_pipe(numeric: list[str], categorical: list[str]):
    num = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    cat = make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore"))
    prep = ColumnTransformer([("num", num, numeric), ("cat", cat, categorical)])
    return make_pipeline(prep, Ridge(alpha=10.0))


def metric(y, pred):
    return (mean_absolute_error(y, pred), mean_squared_error(y, pred)**.5,
            float(np.mean(np.abs((y-pred)/y))*100))


def honest_tests(d: pd.DataFrame):
    print("=== TIME-HONEST SIMPLE RIDGE DIAGNOSTIC ===")
    splits = [("Jan-Aug -> Sep-Oct", d.month.le("2025-08"), d.month.isin(["2025-09", "2025-10"])),
              ("Jan-Jun -> Jul-Aug", d.month.le("2025-06"), d.month.isin(["2025-07", "2025-08"]))]
    out = []
    base_numeric = ["distance", "weight", "market_index"]
    cats = ["equipment"]
    for split_name, trmask, temask in splits:
        tr, te = d[trmask].copy(), d[temask].copy()
        # Learn each observed training month's relationship. For unseen months,
        # the rule uses only the unlabeled monthly quote mean (threshold 2.05).
        signs = tr.groupby("month").apply(lambda g: np.sign(rho(g.quote_signal, g.rate_per_mile)), include_groups=False).to_dict()
        train_sign = tr.month.map(signs).fillna(0).astype(float)
        # Test month sign predictions use unlabeled quote features only.
        qmeans = pd.concat([tr, te]).groupby("month").quote_signal.mean()
        predicted_sign = qmeans.gt(2.05).astype(float).mul(2).sub(1)
        test_sign = te.month.map(predicted_sign).astype(float)
        for variant in ("a: no quote", "b: raw quote", "c: quote x learned regime sign"):
            nums = base_numeric.copy()
            if variant != "a: no quote":
                nums.append("quote_signal")
            trX, teX = tr[nums+cats].copy(), te[nums+cats].copy()
            if variant == "c: quote x learned regime sign":
                trX["quote_x_regime"] = tr.quote_signal.to_numpy()*train_sign.to_numpy()
                teX["quote_x_regime"] = te.quote_signal.to_numpy()*test_sign.to_numpy()
                nums.append("quote_x_regime")
            model = ridge_pipe(nums, cats)
            model.fit(trX, tr.posted_rate)
            pred = np.maximum(1, model.predict(teX))
            mae, rmse, mape = metric(te.posted_rate.to_numpy(), pred)
            out.append({"split": split_name, "variant": variant, "n_train": len(tr), "n_test": len(te),
                        "MAE": mae, "RMSE": rmse, "MAPE_pct": mape})
        print(f"{split_name}: train={len(tr)} test={len(te)}; learned month signs={signs}; "
              f"unlabeled quote-mean signs={qmeans.loc[te.month.unique()].gt(2.05).mul(2).sub(1).to_dict()}")
    print(pd.DataFrame(out).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return pd.DataFrame(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = get_train()
    print("=== QUOTE SIGNAL DAILY REGIME ===")
    daily = day_table(d)
    daily["sign"] = np.sign(daily.rho_rpm)
    # Report every exact sign transition in daily Spearman; no smoothing or
    # significance filter is hidden, so one-day noise is visible.
    transitions = daily.loc[daily.sign.ne(daily.sign.shift()) & daily.sign.shift().notna(), ["date", "rho_rpm", "rho_resid"]]
    daily.to_csv(ROOT / "reports" / "quote_daily_correlations.csv", index=False)
    print(f"daily dates={len(daily)}; valid rho={daily.rho_rpm.notna().sum()}; sign transitions={len(transitions)}")
    print("exact transition dates (previous sign -> new sign):")
    for ix, row in transitions.iterrows():
        prev = daily.loc[ix-1, "sign"] if ix > 0 else np.nan
        print(f"{row.date.date()}: {int(prev):+d} -> {int(np.sign(row.rho_rpm)):+d}; rho RPM={row.rho_rpm:.4f}; rho residual={row.rho_resid:.4f}")
    for col in ("pearson_rpm", "rho_resid", "pearson_resid"):
        signs = np.sign(daily[col]); switch = daily.loc[signs.ne(signs.shift()) & signs.shift().notna(), "date"]
        print(f"{col} sign switches ({len(switch)}): " + ", ".join(switch.dt.strftime("%Y-%m-%d").tolist()))
    print("monthly daily-correlation sign counts:")
    daily["month"] = daily.date.dt.to_period("M").astype(str)
    print(daily.groupby("month").agg(days=("date", "size"), positive=("sign", lambda s: int((s>0).sum())),
        negative=("sign", lambda s: int((s<0).sum())), zero=("sign", lambda s: int((s==0).sum())),
        median_daily_rho=("rho_rpm", "median"), median_daily_resid_rho=("rho_resid", "median")).to_string(float_format=lambda x:f"{x:.3f}"))
    print("monthly whole-period correlations:")
    print(d.groupby("month").apply(lambda g: pd.Series({"n":len(g), "rho_rpm":rho(g.quote_signal,g.rate_per_mile),
          "pearson_rpm":rho(g.quote_signal,g.rate_per_mile,"pearson"), "rho_posted_rate":rho(g.quote_signal,g.posted_rate),
          "rho_residual":rho(g.quote_signal,g.rpm_residual)}), include_groups=False).to_string(float_format=lambda x:f"{x:.4f}"))
    fig, ax = plt.subplots(figsize=(14, 5)); ax.plot(daily.date, daily.rho_rpm, lw=1, label="daily Spearman: RPM");
    ax.plot(daily.date, daily.rho_resid, lw=1, alpha=.75, label="daily Spearman: RPM residual"); ax.axhline(0,color="black",lw=.8); ax.set_ylim(-1,1); ax.legend(); ax.set_title("Daily quote_signal association (small daily samples)"); fig.tight_layout(); fig.savefig(OUT/"quote_daily_regimes.png",dpi=160); plt.close(fig)

    print("=== SHAPE: STRONGLY CORRELATED JANUARY ===")
    jan=d[d.month=="2025-01"].copy(); jan["quote_decile"]=pd.qcut(jan.quote_signal,10,duplicates="drop")
    dec=jan.groupby("quote_decile",observed=True).agg(n=("quote_signal","size"), quote_mean=("quote_signal","mean"), rpm_mean=("rate_per_mile","mean"), posted_mean=("posted_rate","mean"), residual_mean=("rpm_residual","mean")).reset_index()
    print(dec.drop(columns="quote_decile").to_string(index=False,float_format=lambda x:f"{x:.4f}"))
    print("Jan quote correlations: rho RPM %.4f, Pearson RPM %.4f, rho posted %.4f, rho residual %.4f" % (rho(jan.quote_signal,jan.rate_per_mile),rho(jan.quote_signal,jan.rate_per_mile,"pearson"),rho(jan.quote_signal,jan.posted_rate),rho(jan.quote_signal,jan.rpm_residual)))
    lo, hi = jan.rate_per_mile.quantile([.01,.99])
    trimmed = jan[jan.rate_per_mile.between(lo,hi)]
    print(f"January 1st-99th RPM percentile range={lo:.4f}..{hi:.4f}; after trimming it rho RPM={rho(trimmed.quote_signal,trimmed.rate_per_mile):.4f}, Pearson={rho(trimmed.quote_signal,trimmed.rate_per_mile,'pearson'):.4f}; quote range={jan.quote_signal.min():.4f}..{jan.quote_signal.max():.4f}")
    fig,ax=plt.subplots(figsize=(9,5)); ax.plot(dec.quote_mean,dec.rpm_mean,marker="o",label="mean RPM"); ax2=ax.twinx(); ax2.plot(dec.quote_mean,dec.posted_mean,marker="s",color="darkorange",label="mean posted rate"); ax.set_xlabel("Mean quote_signal by decile"); ax.set_ylabel("Mean RPM"); ax2.set_ylabel("Mean posted rate ($)"); ax.set_title("January quote_signal deciles"); fig.tight_layout(); fig.savefig(OUT/"quote_january_deciles.png",dpi=160); plt.close(fig)

    print("=== UNLABELED REGIME SIGNATURE AND LEAVE-ONE-MONTH-OUT ===")
    monthly=d.groupby("month").agg(q_mean=("quote_signal","mean"),q_median=("quote_signal","median"),q_std=("quote_signal","std"),m_mean=("market_index","mean"),m_median=("market_index","median"),m_std=("market_index","std"),n=("date","size"))
    monthly["observed_sign"]=d.groupby("month").apply(lambda g: np.sign(rho(g.quote_signal,g.rate_per_mile)),include_groups=False)
    print(monthly.to_string(float_format=lambda x:f"{x:.4f}"))
    loo=monthly[monthly.observed_sign.ne(0)].copy(); loo["predicted_sign"] = np.where(loo.q_mean>2.05,1,-1); loo["correct"] = loo.predicted_sign.eq(loo.observed_sign)
    print(f"LOMO threshold rule (q_mean > 2.05 => +): accuracy={loo.correct.mean():.3f} ({loo.correct.sum()}/{len(loo)} sign-defined months)")
    print("This is descriptive leave-one-month-out classification: threshold is fixed from the stated hypothesis, not tuned on held-out targets.")
    strong=monthly[monthly.observed_sign.ne(0) & (monthly.index != "2025-08")].copy()
    print("univariate logistic leave-one-month-out accuracy on 9 sign-defined months:")
    for feature in ("q_mean","q_median","q_std","m_mean","m_median","m_std"):
        pred=[]
        for train_i, test_i in LeaveOneOut().split(strong):
            clf=make_pipeline(StandardScaler(),LogisticRegression(C=1.0))
            clf.fit(strong.iloc[train_i][[feature]],(strong.observed_sign.iloc[train_i]>0).astype(int))
            pred.append(int(clf.predict(strong.iloc[test_i][[feature]])[0]))
        acc=np.mean(np.asarray(pred)==(strong.observed_sign.to_numpy()>0))
        print(f"{feature}: {acc:.3f} ({int(acc*len(strong))}/9)")
    print("=== VALIDATION FEATURE-ONLY SPECULATION ===")
    val=pd.read_csv(input_path("validation.csv")); val["date"]=pd.to_datetime(val.date); val["month"]=val.date.dt.to_period("M").astype(str)
    vday=val.groupby("date").agg(q_mean=("quote_signal","mean"),q_median=("quote_signal","median"),q_std=("quote_signal","std"),m_mean=("market_index","mean"),m_median=("market_index","median"),m_std=("market_index","std"))
    print("monthly unlabeled features:\n"+val.groupby("month").agg(q_mean=("quote_signal","mean"),q_median=("quote_signal","median"),q_std=("quote_signal","std"),m_mean=("market_index","mean"),m_median=("market_index","median"),m_std=("market_index","std"),days=("date","nunique"),n=("date","size")).to_string(float_format=lambda x:f"{x:.4f}"))
    print("daily validation quote/market feature stats:\n"+vday.to_string(float_format=lambda x:f"{x:.4f}"))
    for month,g in val.groupby("month"):
        print(f"{month}: quote-mean threshold would speculate sign={'positive' if g.quote_signal.mean()>2.05 else 'negative'}; no target-based verification is possible here")
    print("=== CAN QUOTE SIGNAL BE PREDICTED FROM OTHER COLUMNS? ===")
    features=["distance","weight","market_index","pickup_lat","pickup_lon","delivery_lat","delivery_lon"]
    cats=["pickup","delivery","equipment","month"]
    y=d.quote_signal
    # Random held-out rows test reconstructability of the feature's mapping;
    # temporal generalization is separately covered by the time-honest tests.
    tr_idx, te_idx = train_test_split(np.arange(len(d)),test_size=.2,random_state=7)
    for include_target in (False,True):
        nums=features.copy()
        if include_target: nums += ["posted_rate","rate_per_mile"]
        # target-added R2 is diagnostic only and uses train labels in the fit.
        model=make_pipeline(ColumnTransformer([("num",make_pipeline(SimpleImputer(strategy="median"),StandardScaler()),nums),
            ("cat",make_pipeline(SimpleImputer(strategy="most_frequent"),OneHotEncoder(handle_unknown="ignore",min_frequency=5)),cats)]),
            HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,l2_regularization=1.0,random_state=7))
        # HGBR does not accept sparse one-hot output; use dense preprocessing.
        model[0].set_params(cat__onehotencoder__sparse_output=False)
        model.fit(d.iloc[tr_idx][nums+cats],y.iloc[tr_idx]); pred=model.predict(d.iloc[te_idx][nums+cats])
        print(f"quote regression {'with' if include_target else 'without'} target-derived features; random heldout R2={r2_score(y.iloc[te_idx],pred):.4f}")
    print("Interpret R2 with target-derived features as a leakage diagnostic, never as a deployable input test.")
    honest_tests(d)

    print("=== OTHER STRUCTURE / WEIGHT / GEO CHECKS ===")
    d["distance_bucket"] = pd.cut(d.distance,DIST_BUCKETS,labels=DIST_LABELS,right=False)
    print("RPM by distance bucket and equipment:\n"+d.pivot_table(index="distance_bucket",columns="equipment",values="rate_per_mile",aggfunc="median",observed=False).to_string(float_format=lambda x:f"{x:.3f}"))
    out=d[d.posted_rate>10000]
    print(f">$10k target rows={len(out)}; distance buckets:\n{out.distance_bucket.value_counts().to_string()}; equipment:\n{out.equipment.value_counts().to_string()}; months:\n{out.month.value_counts().sort_index().to_string()}")
    print("top lanes among >$10k:\n"+out.groupby(["pickup","delivery"]).size().sort_values(ascending=False).head(10).to_string())
    print(f"weight/RPM Pearson overall={d.weight.corr(d.rate_per_mile):.4f}; Spearman={d.weight.corr(d.rate_per_mile,method='spearman'):.4f}")
    print("weight/RPM correlations by equipment:\n"+d.groupby("equipment").apply(lambda g:pd.Series({"pearson":g.weight.corr(g.rate_per_mile),"spearman":g.weight.corr(g.rate_per_mile,method='spearman')}),include_groups=False).to_string(float_format=lambda x:f"{x:.4f}"))
    neg=d.loc[d.weight<0,"weight"].abs(); pos=d.loc[d.weight>0,"weight"]
    print(f"abs negative weights n={len(neg)} median={neg.median():.1f} p25={neg.quantile(.25):.1f} p75={neg.quantile(.75):.1f}; positive n={len(pos)} median={pos.median():.1f} p25={pos.quantile(.25):.1f} p75={pos.quantile(.75):.1f}; KS={__import__('scipy').stats.ks_2samp(neg,pos).statistic:.4f}")
    ratio=d.distance / (2*3958.7613*np.arcsin(np.sqrt(np.clip(np.sin(np.radians(d.delivery_lat-d.pickup_lat)/2)**2 + np.cos(np.radians(d.pickup_lat))*np.cos(np.radians(d.delivery_lat))*np.sin(np.radians(d.delivery_lon-d.pickup_lon)/2)**2,0,1))))
    print(f"distance/haversine ratio median={ratio.median():.3f} p10={ratio.quantile(.1):.3f} p90={ratio.quantile(.9):.3f}; ratio/haversine corr with RPM={ratio.corr(d.rate_per_mile):.4f}")
    coords=pd.concat([d[["pickup","pickup_lat","pickup_lon"]].rename(columns={"pickup":"city","pickup_lat":"lat","pickup_lon":"lon"}),d[["delivery","delivery_lat","delivery_lon"]].rename(columns={"delivery":"city","delivery_lat":"lat","delivery_lon":"lon"}),val[["pickup","pickup_lat","pickup_lon"]].rename(columns={"pickup":"city","pickup_lat":"lat","pickup_lon":"lon"}),val[["delivery","delivery_lat","delivery_lon"]].rename(columns={"delivery":"city","delivery_lat":"lat","delivery_lon":"lon"})]).groupby("city").agg(lat=("lat","median"),lon=("lon","median"),lat_n=("lat","nunique"),lon_n=("lon","nunique"))
    print(f"Richmond coordinates={coords.loc['Richmond',['lat','lon']].to_dict() if 'Richmond' in coords.index else 'not found'}; cities coordinate-inconsistent={int(((coords.lat_n>1)|(coords.lon_n>1)).sum())}")
    for col in ["pickup_lat","pickup_lon","delivery_lat","delivery_lon"]:
        print(f"{col} correlation with RPM={d[col].corr(d.rate_per_mile):.4f}")
    traincities=set(d.pickup)|set(d.delivery); valcities=set(val.pickup)|set(val.delivery); novel=valcities-traincities
    involving=val.pickup.isin(novel)|val.delivery.isin(novel)
    print(f"validation rows involving any unseen city={int(involving.sum())}/{len(val)}; unseen cities={len(novel)}")
    for city in sorted(novel):
        print(f"unseen {city}: rows={int(((val.pickup==city)|(val.delivery==city)).sum())}, coordinates={coords.loc[city,['lat','lon']].to_dict() if city in coords.index else 'not found'}")
    print("=== FIGURES ===")
    print("reports/figures/quote_daily_regimes.png; reports/figures/quote_january_deciles.png; reports/quote_daily_correlations.csv")


if __name__ == "__main__":
    main()

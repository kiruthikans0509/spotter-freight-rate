"""Check whether quote_signal is a monthly signed function of distance.

Validation is feature-only. The small LightGBM comparisons use train labels
and chronological folds only; no validation predictions are generated.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error

from .eda import ROOT, input_path

BUCKETS = [-np.inf, 100, 300, 600, 1000, 2000, np.inf]
BUCKET_NAMES = ["<100", "100-300", "300-600", "600-1000", "1000-2000", "2000+"]


def correlations(g: pd.DataFrame) -> dict:
    result = {}
    for xname, x in (("distance", g.distance), ("log_distance", np.log1p(g.distance))):
        result[f"spearman_{xname}"] = spearmanr(g.quote_signal, x).statistic
        result[f"pearson_{xname}"] = pearsonr(g.quote_signal, x).statistic
    return result


def fit_curve(g: pd.DataFrame, bins: int = 25):
    """Quantile-binned median curve, interpolated for each row in the month."""
    work = g[["distance", "quote_signal"]].dropna().copy()
    work["bin"] = pd.qcut(work.distance, q=bins, duplicates="drop")
    curve = work.groupby("bin", observed=True).agg(x=("distance", "median"), y=("quote_signal", "median")).sort_values("x")
    x = curve.x.to_numpy(); y = curve.y.to_numpy()
    fitted = np.interp(g.distance.to_numpy(), x, y)
    amp = float(np.nanmax(y) - np.nanmin(y))
    slope = float(np.corrcoef(x, y)[0, 1]) if len(x) > 1 else 0.0
    sign = int(np.sign(slope))
    return fitted, amp, sign, curve


def read_data():
    train = pd.read_csv(input_path("train_test.csv"))
    val = pd.read_csv(input_path("validation.csv"))
    for frame in (train, val):
        frame["date"] = pd.to_datetime(frame.date)
        frame["month"] = frame.date.dt.to_period("M").astype(str)
        frame["log_distance"] = np.log1p(frame.distance)
    train["rate_per_mile"] = train.posted_rate / train.distance
    train["distance_bucket"] = pd.cut(train.distance, BUCKETS, labels=BUCKET_NAMES, right=False)
    cell_median = train.groupby(["equipment", "distance_bucket"], observed=True).rate_per_mile.transform("median")
    train["target_residual"] = train.rate_per_mile - cell_median
    return train, val


def add_distance_quote_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit an unlabeled distance curve independently for each month."""
    out = frame.copy(); stats=[]; curves=[]
    for month, idx in out.groupby("month").groups.items():
        g=out.loc[idx]
        fitted, amp, sign, curve=fit_curve(g)
        out.loc[idx,"quote_distance_fit"] = fitted
        out.loc[idx,"quote_resid"] = g.quote_signal.to_numpy()-fitted
        out.loc[idx,"quote_resid_signed"] = out.loc[idx,"quote_resid"]*sign
        stats.append({"month":month,"n":len(g),**correlations(g),"curve_amplitude":amp,"curve_sign":sign,
                      "distance_min":g.distance.min(),"distance_max":g.distance.max()})
        curve["month"]=month; curves.append(curve)
    return out, pd.DataFrame(stats).sort_values("month")


def metrics(y, pred):
    return {"MAE":mean_absolute_error(y,pred),"RMSE":mean_squared_error(y,pred)**.5,
            "MAPE_pct":np.mean(np.abs((y-pred)/y))*100}


def main():
    train,val=read_data()
    train, train_stats=add_distance_quote_features(train)
    val, val_stats=add_distance_quote_features(val)
    print("=== TRAIN MONTHLY QUOTE vs DISTANCE ===")
    print(train_stats.to_string(index=False,float_format=lambda x:f"{x:.4f}"))
    print("=== VALIDATION MONTHLY QUOTE vs DISTANCE (NO LABELS) ===")
    print(val_stats.to_string(index=False,float_format=lambda x:f"{x:.4f}"))
    # Residual association is sign-adjusted using that month's unlabeled
    # quote-distance curve only. RPM residual medians are train-label-derived.
    residual_rows=[]
    for month,g in train.groupby("month"):
        sign=int(train_stats.set_index("month").loc[month,"curve_sign"])
        rho=spearmanr(g.quote_resid_signed,g.target_residual).statistic
        residual_rows.append({"month":month,"n":len(g),"curve_sign":sign,"spearman_signed_quote_resid_vs_target_resid":rho})
    print("=== SIGNED QUOTE RESIDUAL vs RPM TARGET RESIDUAL ===")
    print(pd.DataFrame(residual_rows).to_string(index=False,float_format=lambda x:f"{x:.4f}"))

    # Plot per-month binned median curves. No target is used in these curves.
    all_curves=pd.concat([c.assign(dataset="train") for c in []],ignore_index=True) if False else None
    fig,axes=plt.subplots(4,3,figsize=(15,14),sharex=True,sharey=True)
    for ax,month in zip(axes.flat,[f"2025-{m:02d}" for m in range(1,13)]):
        src=train if month<"2025-11" else val
        g=src[src.month==month]
        if g.empty: ax.set_visible(False); continue
        c=fit_curve(g)[3]
        ax.plot(c.x,c.y,marker="."); ax.set_title(month); ax.grid(alpha=.2)
    fig.supxlabel("Distance (miles)"); fig.supylabel("Binned median quote_signal"); fig.tight_layout()
    fig.savefig(ROOT/"reports"/"figures"/"quote_signal_vs_distance.png",dpi=160); plt.close(fig)

    # Fold 3 and 4: only date-based model folds, with monthly curves/signs fit
    # from the month's unlabeled quote and distance feature values.
    print("=== TIME-HONEST LIGHTGBM QUOTE RESIDUAL CHECK ===")
    folds=[("Jan-Jun -> Jul-Aug","2025-06","2025-07","2025-08"),
           ("Jan-Aug -> Sep-Oct","2025-08","2025-09","2025-10")]
    result=[]
    for name,last_train,first_test,last_test in folds:
        tr=train[train.month<=last_train]; te=train[train.month.between(first_test,last_test)]
        for use_quote in (False,True):
            cols=["distance","weight","market_index","equipment"]
            if use_quote: cols += ["quote_resid_signed"]
            categorical=["equipment"]
            Xtr=tr[cols].copy(); Xte=te[cols].copy()
            Xtr["equipment"]=Xtr.equipment.astype("category"); Xte["equipment"]=pd.Categorical(Xte.equipment,categories=Xtr.equipment.cat.categories)
            model=lgb.LGBMRegressor(objective="regression",n_estimators=350,learning_rate=.04,num_leaves=31,
                max_depth=-1,min_child_samples=40,reg_lambda=1.0,random_state=42,n_jobs=-1,verbosity=-1)
            model.fit(Xtr,tr.posted_rate,categorical_feature=categorical)
            pred=np.maximum(model.predict(Xte),1)
            result.append({"fold":name,"features":"with quote_resid_signed" if use_quote else "without quote feature",**metrics(te.posted_rate.to_numpy(),pred)})
    print(pd.DataFrame(result).to_string(index=False,float_format=lambda x:f"{x:.3f}"))
    print("Decision rule: retain quote_signal only if both chronological folds improve and Nov/Dec show a clear, nonzero, identifiable curve sign.")
    print("Assessment: see tables above; the validation feature curves are fitted without labels.")
    print("Figure: reports/figures/quote_signal_vs_distance.png")


if __name__=="__main__": main()

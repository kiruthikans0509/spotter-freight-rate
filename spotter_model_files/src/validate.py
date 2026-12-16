"""Forward-in-time validation and model comparison.

Validation set = Nov/Dec 2025 (future of the training data), so we validate the
same way: train on all months before month M, test on month M, for M = Jul..Oct.
A random split would leak daily market conditions across train/test.

Usage:  python -m src.validate
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostRegressor
from sklearn.linear_model import HuberRegressor

from src.features import BASE_FEATURES, MODEL_FEATURES, prepare

warnings.filterwarnings("ignore")
DATA = Path("data/train_test.csv")
OUT = Path("outputs")
FOLD_MONTHS = (7, 8, 9, 10)

LGB_PARAMS = dict(
    objective="huber", alpha=0.1, learning_rate=0.03, n_estimators=1000,
    num_leaves=15, min_child_samples=100, subsample=0.8, subsample_freq=1,
    colsample_bytree=0.8, reg_lambda=5, verbose=-1,
)


def metrics(y, p, clean_mask):
    ae = np.abs(y - p)
    return {
        "MAE": ae.mean(),
        "MAPE_%": (ae / y).mean() * 100,
        "MedAE": np.median(ae),
        "RMSE": np.sqrt(((y - p) ** 2).mean()),
        "MAE_clean": ae[clean_mask].mean(),
        "MAPE_clean_%": (ae / y)[clean_mask].mean() * 100,
    }


# ---- models: each is fit(train_df, y_train) -> predict(test_df) in dollars ----
def naive_rpm(tr, ytr):
    """Median rate-per-mile by equipment x distance bucket."""
    bins = np.quantile(tr["distance"], np.linspace(0, 1, 11))
    bins[0], bins[-1] = 0, 1e9
    key = lambda d: pd.DataFrame({"e": d["equipment"].values, "b": pd.cut(d["distance"], bins, labels=False)})
    k = key(tr); k["rpm"] = ytr / tr["distance"].values
    table = k.groupby(["e", "b"])["rpm"].median()
    fallback = float(np.median(k["rpm"]))
    def predict(te):
        kk = key(te)
        rpm = pd.Series([table.get((e, b), fallback) for e, b in zip(kk["e"], kk["b"])]).values
        return rpm * te["distance"].values
    return predict


def _lin_X(d):
    return pd.DataFrame({
        "ld": np.log(d["distance"]), "eq1": (d["equipment_code"] == 1) * 1.0,
        "eq2": (d["equipment_code"] == 2) * 1.0, "w": d["weight"].fillna(31000) / 1e4,
    })


def linear_huber(tr, ytr):
    m = HuberRegressor(max_iter=500).fit(_lin_X(tr), np.log(ytr))
    return lambda te: np.exp(m.predict(_lin_X(te)))


def make_lgb(features, seed=0):
    def fit(tr, ytr):
        m = lgb.LGBMRegressor(**LGB_PARAMS, random_state=seed).fit(tr[features], np.log(ytr))
        return lambda te: np.exp(m.predict(te[features]))
    return fit


def make_cat(features):
    def fit(tr, ytr):
        m = CatBoostRegressor(loss_function="RMSE", iterations=1500, learning_rate=0.06, depth=7,
                              verbose=0, random_seed=0).fit(tr[features], np.log(ytr))
        return lambda te: np.exp(m.predict(te[features]))
    return fit


def make_blend(features):
    f1, f2 = make_lgb(features), make_cat(features)
    def fit(tr, ytr):
        p1, p2 = f1(tr, ytr), f2(tr, ytr)
        return lambda te: np.sqrt(p1(te) * p2(te))  # geometric mean (log-space average)
    return fit


MODELS = {
    "1 naive median rate/mile": naive_rpm,
    "2 linear Huber (log)": linear_huber,
    "3 LightGBM + market_index + quote_signal": make_lgb(BASE_FEATURES),
    "4 LightGBM (chosen, no market_index/quote_signal)": make_lgb(MODEL_FEATURES),
    "5 CatBoost (log, no mi/qs)": make_cat(MODEL_FEATURES),
    "6 blend LightGBM + CatBoost": make_blend(MODEL_FEATURES),
}


def main():
    OUT.mkdir(exist_ok=True)
    df = prepare(pd.read_csv(DATA))
    df["month"] = df["date"].dt.month
    y = df["posted_rate"].values
    rpm = y / df["distance"].values
    clean_mask = (rpm > 1) & (rpm < 5)  # excludes ~1.4% implausible rate-per-mile rows

    rows = []
    for name, build in MODELS.items():
        for m in FOLD_MONTHS:
            a, b = (df["month"] < m).values, (df["month"] == m).values
            pred = build(df[a], y[a])(df[b])
            rows.append({"model": name, "test_month": m, **metrics(y[b], pred, clean_mask[b])})
        print("done:", name, flush=True)
    by_fold = pd.DataFrame(rows)
    summary = by_fold.drop(columns="test_month").groupby("model").mean().round(3)
    by_fold.round(3).to_csv(OUT / "cv_by_fold.csv", index=False)
    summary.to_csv(OUT / "cv_results.csv")
    print("\nForward-chaining CV (mean over test months Jul-Oct):")
    print(summary.to_string())

    # Unseen-city stress test: validation.csv has 8 cities never seen in training.
    rng = np.random.default_rng(42)
    cities = sorted(set(df["pickup"]) | set(df["delivery"]))
    held = set(rng.choice(cities, 8, replace=False))
    touches = df["pickup"].isin(held) | df["delivery"].isin(held)
    a, b = ((df["month"] < 10) & ~touches).values, ((df["month"] == 10) & touches).values
    pred = make_lgb(MODEL_FEATURES)(df[a], y[a])(df[b])
    full = make_lgb(MODEL_FEATURES)(df[(df["month"] < 10).values], y[(df["month"] < 10).values])(df[b])
    stress = pd.DataFrame({
        "setting": ["cities unseen in training", "cities seen in training"],
        "rows": [int(b.sum())] * 2,
        **{k: [metrics(y[b], pred, clean_mask[b])[k], metrics(y[b], full, clean_mask[b])[k]]
           for k in ("MAE", "MAPE_%", "MAE_clean", "MAPE_clean_%")},
    }).round(3)
    stress.to_csv(OUT / "unseen_city_stress_test.csv", index=False)
    print("\nUnseen-city stress test (October rows touching 8 held-out cities):")
    print(stress.to_string(index=False))


if __name__ == "__main__":
    main()

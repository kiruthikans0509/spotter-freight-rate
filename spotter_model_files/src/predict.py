"""Fit the final model on all labeled data and write the submission files.

Outputs
  validation_predictions.csv          (load_id,predicted_rate)  - 12,000 rows
  outputs/december_chart_inputs.csv   (completed December file, original 7 columns)

Usage:  python -m src.predict
Then:   python score.py --predictions validation_predictions.csv \
                        --december-predictions outputs/december_chart_inputs.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb

from src.features import MODEL_FEATURES, prepare
from src.validate import LGB_PARAMS

DATA = Path("data")
OUT = Path("outputs")
SEEDS = (0, 1, 2, 3, 4)


def city_coordinates(*frames: pd.DataFrame) -> pd.DataFrame:
    """City -> (lat, lon). Coordinates are constant per city in the supplied data."""
    parts = []
    for f in frames:
        for side in ("pickup", "delivery"):
            parts.append(f[[side, f"{side}_lat", f"{side}_lon"]].set_axis(["city", "lat", "lon"], axis=1))
    return pd.concat(parts).drop_duplicates("city").set_index("city")


def build_december_frame(dec: pd.DataFrame, coords: pd.DataFrame) -> pd.DataFrame:
    """December rows need the same columns as training. Only the date varies."""
    out = dec.copy()
    out["pickup_lat"] = out["pickup"].map(coords["lat"])
    out["pickup_lon"] = out["pickup"].map(coords["lon"])
    out["delivery_lat"] = out["delivery"].map(coords["lat"])
    out["delivery_lon"] = out["delivery"].map(coords["lon"])
    # Not available for December and not used by the final model.
    out["market_index"] = np.nan
    out["quote_signal"] = np.nan
    return out


def main():
    OUT.mkdir(exist_ok=True)
    train = pd.read_csv(DATA / "train_test.csv")
    val = pd.read_csv(DATA / "validation.csv")
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    dec = pd.read_csv(DATA / "december_chart_inputs.csv")

    X_train = prepare(train)
    y_log = np.log(train["posted_rate"].values)

    models = [lgb.LGBMRegressor(**LGB_PARAMS, random_state=s).fit(X_train[MODEL_FEATURES], y_log) for s in SEEDS]
    predict = lambda X: np.exp(np.mean([m.predict(X[MODEL_FEATURES]) for m in models], axis=0))

    # --- 12,000 validation loads ---
    pred_val = pd.Series(predict(prepare(val)), index=val["load_id"])
    sub = template[["load_id"]].copy()
    sub["predicted_rate"] = sub["load_id"].map(pred_val).round(2)
    assert sub["predicted_rate"].notna().all() and (sub["predicted_rate"] > 0).all()
    sub.to_csv("validation_predictions.csv", index=False)

    # --- 31 December chart rows ---
    dec_frame = build_december_frame(dec, city_coordinates(train, val))
    dec_pred = predict(prepare(dec_frame))
    dec_out = dec.copy()
    dec_out["predicted_rate"] = np.round(dec_pred, 2)
    dec_out.to_csv(OUT / "december_chart_inputs.csv", index=False)

    print(f"validation_predictions.csv: {len(sub):,} rows, "
          f"mean ${sub['predicted_rate'].mean():,.0f}, median ${sub['predicted_rate'].median():,.0f}")
    print(f"December predictions: min ${dec_pred.min():,.2f}  max ${dec_pred.max():,.2f}")


if __name__ == "__main__":
    main()

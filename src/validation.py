"""Chronological folds and diagnostic metrics for posted-rate models."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DIST_EDGES=[-np.inf,100,300,600,1000,2000,np.inf]
DIST_LABELS=["<100","100-300","300-600","600-1000","1000-2000","2000+"]


@dataclass(frozen=True)
class TimeFold:
    name: str
    train_start: str
    train_end: str
    test_start: str
    test_end: str


FOLDS=[
    TimeFold("fold1","2025-01","2025-02","2025-03","2025-04"),
    TimeFold("fold2","2025-01","2025-04","2025-05","2025-06"),
    TimeFold("fold3","2025-01","2025-06","2025-07","2025-08"),
    TimeFold("fold4","2025-01","2025-08","2025-09","2025-10"),
]


def get_fold_indices(frame: pd.DataFrame, fold: TimeFold):
    date=pd.to_datetime(frame.date)
    month=date.dt.to_period("M").astype(str)
    train=month.between(fold.train_start,fold.train_end)
    test=month.between(fold.test_start,fold.test_end)
    if not train.any() or not test.any(): raise ValueError(f"Empty split for {fold.name}")
    train_max=date[train].max(); test_min=date[test].min()
    assert train_max < test_min, f"Chronology violation in {fold.name}: {train_max} >= {test_min}"
    assert not (date[train] > test_min).any()
    return np.flatnonzero(train.to_numpy()),np.flatnonzero(test.to_numpy())


def metric_values(y_true, y_pred):
    y=np.asarray(y_true,dtype=float); p=np.asarray(y_pred,dtype=float)
    e=np.abs(y-p)
    denom=np.abs(y)+np.abs(p)
    return {"n":len(y),"MAE":float(e.mean()),"RMSE":float(np.sqrt(np.mean((y-p)**2))),
            "MAPE_pct":float(100*np.mean(e/np.maximum(np.abs(y),1e-9))),
            "sMAPE_pct":float(100*np.mean(2*e/np.maximum(denom,1e-9))),
            "MdAPE_pct":float(100*np.median(e/np.maximum(np.abs(y),1e-9))),
            "WAPE_pct":float(100*e.sum()/max(np.abs(y).sum(),1e-9))}


def detailed_metrics(test: pd.DataFrame, y_true, y_pred, train_p99: float,
                     training_lanes: set[tuple[str,str]], fold: str, model: str):
    frame=test.copy().reset_index(drop=True)
    y=np.asarray(y_true); p=np.asarray(y_pred)
    frame["_y"]=y; frame["_p"]=p
    frame["distance_bucket"]=pd.cut(frame.distance,DIST_EDGES,labels=DIST_LABELS,right=False)
    lanes=set(zip(frame.pickup.astype(str),frame.delivery.astype(str)))
    frame["lane_seen"]=[(str(a),str(b)) in training_lanes for a,b in zip(frame.pickup,frame.delivery)]
    groups=[("all","all",np.ones(len(frame),dtype=bool)),
            ("trimmed_below_train_p99","all",frame._y.to_numpy()<train_p99)]
    for cat in frame.equipment.dropna().unique(): groups.append(("equipment",str(cat),frame.equipment.eq(cat).to_numpy()))
    for cat in DIST_LABELS: groups.append(("distance_bucket",cat,frame.distance_bucket.astype(str).eq(cat).to_numpy()))
    groups += [("lane_seen","seen",frame.lane_seen.to_numpy()),("lane_seen","unseen",~frame.lane_seen.to_numpy())]
    rows=[]
    for dimension,value,mask in groups:
        if mask.sum()==0: continue
        rows.append({"fold":fold,"model":model,"dimension":dimension,"group":value,**metric_values(frame._y.to_numpy()[mask],frame._p.to_numpy()[mask])})
    return rows


def describe_folds(frame: pd.DataFrame) -> pd.DataFrame:
    date=pd.to_datetime(frame.date)
    rows=[]
    for fold in FOLDS:
        tr,te=get_fold_indices(frame,fold)
        train=frame.iloc[tr]; test=frame.iloc[te]
        row={"fold":fold.name,"train_dates":f"{date.iloc[tr].min().date()}..{date.iloc[tr].max().date()}",
             "test_dates":f"{date.iloc[te].min().date()}..{date.iloc[te].max().date()}","train_rows":len(tr),"test_rows":len(te)}
        rows.append(row)
    return pd.DataFrame(rows)


if __name__=="__main__":
    from .eda import input_path
    data=pd.read_csv(input_path("train_test.csv")); data["date"]=pd.to_datetime(data.date)
    print(describe_folds(data).to_string(index=False))

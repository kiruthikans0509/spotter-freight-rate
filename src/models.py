"""Model factories and target transformations used by train_compare."""
from __future__ import annotations

import numpy as np
import lightgbm as lgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


SEED=42


def make_lightgbm(objective="regression"):
    return lgb.LGBMRegressor(objective=objective,n_estimators=350,learning_rate=.04,num_leaves=31,
        min_child_samples=40,reg_lambda=1.0,random_state=SEED,n_jobs=-1,verbosity=-1)


def make_ridge(feature_columns, categorical_columns, alpha=20.0):
    cat=[c for c in categorical_columns if c in feature_columns]
    num=[c for c in feature_columns if c not in cat]
    numeric=make_pipeline(SimpleImputer(strategy="median"),StandardScaler())
    categoric=make_pipeline(SimpleImputer(strategy="most_frequent"),OneHotEncoder(handle_unknown="ignore"))
    transform=ColumnTransformer([("numeric",numeric,num),("categorical",categoric,cat)],sparse_threshold=1.0)
    return make_pipeline(transform,Ridge(alpha=alpha,solver="lsqr"))


def fit_predict_target(model, X_train, y_rate, X_test, distance_train, distance_test, variant):
    """Fit a target variant; return positive posted-rate predictions and metadata."""
    y_rate=np.asarray(y_rate,dtype=float); distance_train=np.asarray(distance_train,dtype=float); distance_test=np.asarray(distance_test,dtype=float)
    meta={"smearing_factor":np.nan}
    if variant=="posted_rate":
        y=y_rate*distance_train
        model.fit(X_train,y)
        pred=model.predict(X_test)
    elif variant=="log_posted_rate":
        y=np.log(np.maximum(y_rate*distance_train,1e-8))
        model.fit(X_train,y)
        pred=np.exp(np.clip(model.predict(X_test),-10,15))
    elif variant=="rate_per_mile":
        y=y_rate
        model.fit(X_train,y)
        pred=model.predict(X_test)*distance_test
    elif variant in ("log_rate_per_mile","log_rate_per_mile_smearing"):
        y=np.log(np.maximum(y_rate,1e-8))
        model.fit(X_train,y)
        train_pred=model.predict(X_train)
        smear=float(np.mean(np.exp(np.clip(y-train_pred,-20,20))))
        meta["smearing_factor"]=smear
        factor=smear if variant.endswith("smearing") else 1.0
        pred=np.exp(np.clip(model.predict(X_test),-10,10))*distance_test*factor
    else:
        raise ValueError(f"Unknown target variant: {variant}")
    return np.maximum(1.0,np.asarray(pred,dtype=float)),meta


def make_baseline_predictions(train, test):
    train=train.copy(); test=test.copy()
    train["rpm"]=train.posted_rate/train.distance
    global_rpm=float(train.rpm.median())
    global_pred=global_rpm*test.distance.to_numpy()
    train["distance_bucket"]=np.select([train.distance<100,train.distance<300,train.distance<600,train.distance<1000,train.distance<2000],
        ["<100","100-300","300-600","600-1000","1000-2000"],default="2000+")
    test["distance_bucket"]=np.select([test.distance<100,test.distance<300,test.distance<600,test.distance<1000,test.distance<2000],
        ["<100","100-300","300-600","600-1000","1000-2000"],default="2000+")
    med=train.groupby(["equipment","distance_bucket"]).rpm.median()
    fallback=train.groupby("equipment").rpm.median().to_dict()
    cells=[(e,b) for e,b in zip(test.equipment,test.distance_bucket)]
    group_pred=np.array([med.get(k,fallback.get(k[0],global_rpm)) for k in cells])*test.distance.to_numpy()
    return {"baseline_global_median_rpm":np.maximum(1,global_pred),
            "baseline_equipment_distance_median_rpm":np.maximum(1,group_pred)}

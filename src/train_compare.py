"""Train-fold-only chronological comparison; diagnostic models, no final predictions."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .cleaning import FreightCleaner
from .eda import input_path
from .features import FeatureBuilder
from .models import make_baseline_predictions, make_lightgbm, make_ridge, fit_predict_target
from .validation import FOLDS, describe_folds, get_fold_indices, metric_values, detailed_metrics

SEED=42
TARGET_VARIANTS=["posted_rate","log_posted_rate","rate_per_mile","log_rate_per_mile","log_rate_per_mile_smearing"]
METRICS=["MAE","RMSE","MAPE_pct","sMAPE_pct","MdAPE_pct","WAPE_pct"]
OUT=Path(__file__).resolve().parents[1]/"reports"


def load_training():
    frame=pd.read_csv(input_path("train_test.csv"))
    frame["date"]=pd.to_datetime(frame.date)
    frame["distance_bucket"]=pd.cut(frame.distance,[-np.inf,100,300,600,1000,2000,np.inf],
        labels=["<100","100-300","300-600","600-1000","1000-2000","2000+"],right=False)
    return frame


def _run_prediction(model_name, pred, tr, te, test_idx, rows, detailed, prediction_store):
    y=te.posted_rate.to_numpy()
    pred=np.maximum(1.0,np.asarray(pred,dtype=float))
    met=metric_values(y,pred)
    rows.append({"fold":None,"model":model_name,**met})
    train_lanes=set(zip(tr.pickup.astype(str),tr.delivery.astype(str)))
    detailed.extend(detailed_metrics(te,y,pred,float(tr.posted_rate.quantile(.99)),train_lanes,"",model_name))
    prediction_store[(model_name,test_idx)]=pred
    return pred


def _drop_columns(features: pd.DataFrame, drop: str):
    cols=list(features.columns)
    if drop=="market": remove=[c for c in cols if c.startswith("market_index")]
    elif drop=="geography": remove=[c for c in cols if c in {"pickup","delivery","lane","unordered_lane","pickup_lat","pickup_lon","delivery_lat","delivery_lon"}]
    elif drop=="target_encodings": remove=[c for c in cols if c.endswith("_te") or c=="target_encoding_fallback_level"]
    elif drop=="lat_lon": remove=[c for c in cols if c in {"pickup_lat","pickup_lon","delivery_lat","delivery_lon"}]
    elif drop=="market_7d": remove=["market_index_7d_mean"]
    else: remove=[]
    return features.drop(columns=remove,errors="ignore")


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    raw=load_training()
    folds_table=describe_folds(raw)
    folds_table.to_csv(OUT/"time_folds.csv",index=False)
    print("=== CHRONOLOGICAL FOLDS ===")
    print(folds_table.to_string(index=False))
    fold_data=[]; overall_rows=[]; detailed_rows=[]; prediction_store={}; smear_records=[]
    # Prepare each fold once. Cleaning medians, target encoders, and feature
    # vocabularies are fitted only on that fold's training partition.
    for fold in FOLDS:
        tr_i,te_i=get_fold_indices(raw,fold)
        tr=raw.iloc[tr_i].copy(); te=raw.iloc[te_i].copy()
        cleaner=FreightCleaner().fit(tr)
        ctr=cleaner.transform(tr); cte=cleaner.transform(te)
        y_rpm=tr.posted_rate/tr.distance
        builder=FeatureBuilder()
        Xtr=builder.fit_transform_train(ctr,y_rpm)
        Xte=builder.transform(cte)
        fold_data.append({"fold":fold,"tr":tr,"te":te,"Xtr":Xtr,"Xte":Xte,"y_rpm":y_rpm,
                          "cats":builder.categorical_columns_,"test_idx":te_i[0]})
        print(f"Prepared {fold.name}: X_train={Xtr.shape}, X_test={Xte.shape}, target encodings OOF by earlier date")

    # Two robust baselines.
    for fd in fold_data:
        fold=fd["fold"]; tr=fd["tr"]; te=fd["te"]
        for name,pred in make_baseline_predictions(tr,te).items():
            _run_prediction(name,pred,tr,te,fd["test_idx"],overall_rows,detailed_rows,prediction_store)
            overall_rows[-1]["fold"]=fold.name
        # The empty expression above intentionally has no side effect; stamp
        # the appended detailed records with this fold name.
        for row in detailed_rows:
            if row["fold"]=="": row["fold"]=fold.name

    # Ridge on the same default engineered features and folds.
    for fd in fold_data:
        fold=fd["fold"]; tr=fd["tr"]; te=fd["te"]
        model=make_ridge(list(fd["Xtr"].columns),fd["cats"],alpha=20.0)
        model.fit(fd["Xtr"],tr.posted_rate)
        pred=np.maximum(1,model.predict(fd["Xte"]))
        name="ridge_engineered"
        _run_prediction(name,pred,tr,te,fd["test_idx"],overall_rows,detailed_rows,prediction_store)
        overall_rows[-1]["fold"]=fold.name
        for row in detailed_rows:
            if row["fold"]=="": row["fold"]=fold.name

    # Default-ish LightGBM target parameterization comparison.
    for fd in fold_data:
        fold=fd["fold"]; tr=fd["tr"]; te=fd["te"]
        cats=[c for c in fd["cats"] if c in fd["Xtr"]]
        Xt=fd["Xtr"].copy(); Xv=fd["Xte"].copy()
        for c in cats:
            Xt[c]=Xt[c].astype("category")
            Xv[c]=pd.Categorical(Xv[c],categories=Xt[c].cat.categories)
        for variant in TARGET_VARIANTS:
            model=make_lightgbm("regression")
            pred,meta=fit_predict_target(model,Xt,tr.posted_rate/tr.distance,Xv,tr.distance,te.distance,variant)
            name=f"lightgbm_target_{variant}"
            _run_prediction(name,pred,tr,te,fd["test_idx"],overall_rows,detailed_rows,prediction_store)
            overall_rows[-1]["fold"]=fold.name
            smear_records.append({"fold":fold.name,"target_variant":variant,**meta})
            for row in detailed_rows:
                if row["fold"]=="": row["fold"]=fold.name

    first=pd.DataFrame(overall_rows)
    means=first.groupby("model").MAE.mean().sort_values()
    default_targets=[f"lightgbm_target_{v}" for v in TARGET_VARIANTS]
    best_target=min(default_targets,key=lambda name:means[name])
    target_variant=best_target.removeprefix("lightgbm_target_")
    print(f"Best default LGBM target by mean fold MAE: {target_variant}")

    # Objective comparison on the selected target variant.
    objective_names=[]
    for fd in fold_data:
        fold=fd["fold"]; tr=fd["tr"]; te=fd["te"]
        Xt=fd["Xtr"].copy(); Xv=fd["Xte"].copy()
        cats=[c for c in fd["cats"] if c in Xt]
        for c in cats:
            Xt[c]=Xt[c].astype("category"); Xv[c]=pd.Categorical(Xv[c],categories=Xt[c].cat.categories)
        for objective in ("regression","l1","huber"):
            model=make_lightgbm(objective)
            pred,meta=fit_predict_target(model,Xt,tr.posted_rate/tr.distance,Xv,tr.distance,te.distance,target_variant)
            name=f"lightgbm_best_target_{target_variant}_objective_{objective}"
            objective_names.append(name)
            _run_prediction(name,pred,tr,te,fd["test_idx"],overall_rows,detailed_rows,prediction_store)
            overall_rows[-1]["fold"]=fold.name
            for row in detailed_rows:
                if row["fold"]=="": row["fold"]=fold.name
    objdf=pd.DataFrame(overall_rows)
    objective_means=objdf[objdf.model.isin(objective_names)].groupby("model").MAE.mean()
    best_objective_model=objective_means.idxmin()
    best_objective=best_objective_model.rsplit("_",1)[-1]
    print(f"Best objective by mean fold MAE: {best_objective}")

    # Feature ablations using the best LightGBM target/objective choice.
    ablation_names=[]
    for fd in fold_data:
        fold=fd["fold"]; tr=fd["tr"]; te=fd["te"]
        Xt0=fd["Xtr"].copy(); Xv0=fd["Xte"].copy()
        cats_all=[c for c in fd["cats"] if c in Xt0]
        variants={
            "ablation_remove_market":("market",None),
            "ablation_remove_geography":("geography",None),
            "ablation_remove_target_encodings":("target_encodings",None),
            "ablation_remove_lat_lon":("lat_lon",None),
        }
        # Refit same best model on feature matrices with specified groups removed.
        for name,(drop,_) in variants.items():
            Xt=_drop_columns(Xt0,drop); Xv=_drop_columns(Xv0,drop)
            cats=[c for c in cats_all if c in Xt]
            for c in cats:
                Xt[c]=Xt[c].astype("category"); Xv[c]=pd.Categorical(Xv[c],categories=Xt[c].cat.categories)
            model=make_lightgbm(best_objective)
            pred,meta=fit_predict_target(model,Xt,tr.posted_rate/tr.distance,Xv,tr.distance,te.distance,target_variant)
            ablation_names.append(name)
            _run_prediction(name,pred,tr,te,fd["test_idx"],overall_rows,detailed_rows,prediction_store)
            overall_rows[-1]["fold"]=fold.name
            for row in detailed_rows:
                if row["fold"]=="": row["fold"]=fold.name
        # Explicit incremental 7-day market mean comparison, against identical
        # features with only that column removed.
        base=_drop_columns(Xt0,"market_7d"); basev=_drop_columns(Xv0,"market_7d")
        basecats=[c for c in cats_all if c in base]
        for c in basecats:
            base[c]=base[c].astype("category"); basev[c]=pd.Categorical(basev[c],categories=base[c].cat.categories)
        model=make_lightgbm(best_objective)
        pred,meta=fit_predict_target(model,base,tr.posted_rate/tr.distance,basev,tr.distance,te.distance,target_variant)
        name="ablation_without_7d_market_mean"
        _run_prediction(name,pred,tr,te,fd["test_idx"],overall_rows,detailed_rows,prediction_store)
        overall_rows[-1]["fold"]=fold.name
        for row in detailed_rows:
            if row["fold"]=="": row["fold"]=fold.name
        Xt=Xt0.copy(); Xv=Xv0.copy()
        for c in cats_all:
            Xt[c]=Xt[c].astype("category"); Xv[c]=pd.Categorical(Xv[c],categories=Xt[c].cat.categories)
        model=make_lightgbm(best_objective)
        pred,meta=fit_predict_target(model,Xt,tr.posted_rate/tr.distance,Xv,tr.distance,te.distance,target_variant)
        name="ablation_add_7d_market_mean"
        ablation_names.append(name)
        _run_prediction(name,pred,tr,te,fd["test_idx"],overall_rows,detailed_rows,prediction_store)
        overall_rows[-1]["fold"]=fold.name
        for row in detailed_rows:
            if row["fold"]=="": row["fold"]=fold.name

    allres=pd.DataFrame(overall_rows)
    fold4=FOLDS[-1].name
    summary=[]
    for model,g in allres.groupby("model"):
        row={"model":model}
        for metric in METRICS:
            row[f"{metric}_mean"]=g[metric].mean(); row[f"{metric}_std"]=g[metric].std(ddof=0)
            f4=g[g.fold==fold4]
            row[f"{metric}_fold4"]=float(f4[metric].iloc[0]) if not f4.empty else np.nan
        summary.append(row)
    summary=pd.DataFrame(summary).sort_values("MAE_mean")
    summary.to_csv(OUT/"model_comparison.csv",index=False)
    absummary=summary[summary.model.str.startswith("ablation_")].copy()
    absummary.to_csv(OUT/"model_ablation.csv",index=False)
    detail=pd.DataFrame(detailed_rows)
    detail.to_csv(OUT/"fold_detailed_metrics.csv",index=False)
    pd.DataFrame(smear_records).to_csv(OUT/"log_rpm_smearing.csv",index=False)

    best_model=str(summary.iloc[0].model)
    best_fold4_pred=prediction_store[(best_model,fold_data[-1]["test_idx"])]
    fd=fold_data[-1]; tr=fd["tr"]; te=fd["te"]
    best_breakdown=detailed_metrics(te,te.posted_rate,best_fold4_pred,float(tr.posted_rate.quantile(.99)),
        set(zip(tr.pickup.astype(str),tr.delivery.astype(str))),"fold4",best_model)
    pd.DataFrame(best_breakdown).to_csv(OUT/"best_model_fold4_breakdown.csv",index=False)
    # Numeric feature range flags on fold 4 for a model with engineered inputs.
    if best_model=="ridge_engineered":
        xtr=fd["Xtr"]; xte=fd["Xte"]
    else:
        # For a model-level extrapolation audit, use the full engineered matrix.
        xtr=fd["Xtr"]; xte=fd["Xte"]
    numeric=[c for c in xtr.columns if pd.api.types.is_numeric_dtype(xtr[c])]
    ext=[]
    for c in numeric:
        lo=xtr[c].min(); hi=xtr[c].max(); mask=(xte[c]<lo)|(xte[c]>hi)
        ext.append({"feature":c,"train_min":lo,"train_max":hi,"fold4_out_of_range_rows":int(mask.sum()),"fold4_rows":len(xte),"share":float(mask.mean())})
    pd.DataFrame(ext).to_csv(OUT/"fold4_feature_extrapolation.csv",index=False)
    ylo=tr.posted_rate.min(); yhi=tr.posted_rate.max()
    pd.DataFrame([{"best_model_by_mean_MAE":best_model,"fold4_positive_predictions":int((best_fold4_pred>0).sum()),"fold4_rows":len(te),
        "train_target_min":ylo,"train_target_max":yhi,"fold4_pred_below_train_target_min":int((best_fold4_pred<ylo).sum()),
        "fold4_pred_above_train_target_max":int((best_fold4_pred>yhi).sum()),"best_LGBM_target_variant":target_variant,"best_LGBM_objective":best_objective}]).to_csv(OUT/"fold4_prediction_checks.csv",index=False)
    print("=== MODEL COMPARISON (MEAN MAE, FOLD 4) ===")
    print(summary[["model","MAE_mean","MAE_std","MAE_fold4","RMSE_fold4","MAPE_pct_fold4"]].head(25).to_string(index=False,float_format=lambda x:f"{x:.3f}"))
    print("=== ABLATIONS ===")
    print(absummary[["model","MAE_mean","MAE_std","MAE_fold4","RMSE_fold4","MAPE_pct_fold4"]].to_string(index=False,float_format=lambda x:f"{x:.3f}"))
    print("=== BEST MODEL FOLD4 CHECKS ===")
    print(f"best={best_model}; positives={(best_fold4_pred>0).sum()}/{len(te)}; training target range=${ylo:.2f}..${yhi:.2f}; predictions outside target range={(best_fold4_pred<ylo).sum()+(best_fold4_pred>yhi).sum()}")
    print("Saved reports/model_comparison.csv, model_ablation.csv, fold_detailed_metrics.csv, best_model_fold4_breakdown.csv and extrapolation checks.")


if __name__=="__main__": main()

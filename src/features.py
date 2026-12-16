"""Train-fitted freight feature construction with chronological OOF encodings."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


DEFAULT_FLAGS = {
    "numeric": True, "equipment": True, "time": True, "market": True,
    "geography": True, "target_encodings": True, "interactions": True,
    "quote_signal": False,
}


def haversine_miles(frame: pd.DataFrame) -> np.ndarray:
    r = 3958.7613
    a1, o1, a2, o2 = [np.radians(pd.to_numeric(frame[c], errors="coerce").to_numpy())
                      for c in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon")]
    a = np.sin((a2-a1)/2)**2 + np.cos(a1)*np.cos(a2)*np.sin((o2-o1)/2)**2
    return 2*r*np.arcsin(np.sqrt(np.clip(a,0,1)))


@dataclass
class FeatureBuilder:
    """Build model matrices from `FreightCleaner.transform` output.

    `fit_transform_train` generates per-date expanding OOF target encodings:
    every row is encoded from strictly earlier dates. The first date uses a
    fixed 1 USD/mi prior until historical observations exist. `transform`
    uses maps learned from the training fold only.
    """
    flags: dict[str, bool] = field(default_factory=lambda: DEFAULT_FLAGS.copy())
    smoothing: float = 20.0
    category_levels_: dict[str, list] = field(default_factory=dict)
    target_maps_: dict[str, dict] = field(default_factory=dict)
    equipment_map_: dict[str, float] = field(default_factory=dict)
    global_mean_: float = 0.0
    training_daily_market_: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    fitted_: bool = False
    categorical_columns_: list[str] = field(default_factory=list)

    def __post_init__(self):
        self.flags = {**DEFAULT_FLAGS, **self.flags}

    @staticmethod
    def _keys(frame: pd.DataFrame) -> dict[str, pd.Series]:
        ordered = frame.pickup.astype(str) + "->" + frame.delivery.astype(str)
        unordered = pd.Series(["<->".join(sorted((str(a),str(b)))) for a,b in zip(frame.pickup,frame.delivery)], index=frame.index)
        return {"pickup":frame.pickup.astype(str), "delivery":frame.delivery.astype(str), "lane":ordered, "unordered_lane":unordered}

    def _maps_from_history(self, hist: pd.DataFrame, y: pd.Series):
        prior=float(y.mean()) if len(y) else 1.0
        maps={}
        keys=self._keys(hist)
        for name, series in keys.items():
            stats=pd.DataFrame({"key":series.to_numpy(),"y":y.to_numpy()}).groupby("key").y.agg(["sum","count"])
            maps[name]={str(k):(float(row["sum"]),int(row["count"])) for k,row in stats.iterrows()}
        equip=hist.assign(_y=y.to_numpy()).groupby("equipment")._y.agg(["sum","count"])
        emap={str(k):(float(row["sum"]),int(row["count"])) for k,row in equip.iterrows()}
        return maps,emap,prior

    def _smoothed(self, entry, prior):
        if entry is None: return None
        total,count=entry
        return (total+self.smoothing*prior)/(count+self.smoothing)

    def _encode_one(self, row, maps, emap, prior):
        pickup=str(row.pickup); delivery=str(row.delivery); lane=pickup+"->"+delivery
        unordered="<->".join(sorted((pickup,delivery))); equip=str(row.equipment)
        p=self._smoothed(maps.get("pickup",{}).get(pickup),prior)
        q=self._smoothed(maps.get("delivery",{}).get(delivery),prior)
        e=self._smoothed(emap.get(equip),prior)
        city_fallback=np.mean([v for v in (p,q) if v is not None]) if (p is not None or q is not None) else None
        fallback=city_fallback if city_fallback is not None else (e if e is not None else prior)
        lanev=self._smoothed(maps.get("lane",{}).get(lane),prior)
        uv=self._smoothed(maps.get("unordered_lane",{}).get(unordered),prior)
        return {"pickup_te":p if p is not None else (e if e is not None else prior),
                "delivery_te":q if q is not None else (e if e is not None else prior),
                "lane_te":lanev if lanev is not None else fallback,
                "unordered_lane_te":uv if uv is not None else fallback,
                "target_encoding_fallback_level":0 if lanev is not None else (1 if city_fallback is not None else (2 if e is not None else 3))}

    @staticmethod
    def _daily_market(frame: pd.DataFrame) -> pd.Series:
        if "market_index_daily" in frame:
            return frame.groupby(frame.date.dt.normalize()).market_index_daily.median()
        return frame.groupby(frame.date.dt.normalize()).market_index.median()

    def _time_market(self, frame: pd.DataFrame, include_training_history: bool) -> pd.Series:
        current=self._daily_market(frame)
        history=self.training_daily_market_ if include_training_history else pd.Series(dtype=float)
        daily=pd.concat([history,current]).groupby(level=0).last().sort_index()
        calendar=pd.date_range(daily.index.min(),daily.index.max(),freq="D")
        daily=daily.reindex(calendar).ffill()
        trailing=daily.rolling(7,min_periods=1).mean()
        return pd.Series(frame.date.dt.normalize().map(trailing),index=frame.index)

    def _base_features(self, cleaned: pd.DataFrame, include_training_history: bool) -> pd.DataFrame:
        f=pd.DataFrame(index=cleaned.index)
        distance=pd.to_numeric(cleaned.distance,errors="coerce").clip(lower=0)
        f["distance"]=distance; f["log_distance"]=np.log1p(distance)
        f["short_haul_flag"]=cleaned.get("short_haul_flag",distance.lt(100).astype("int8")).astype("int8")
        weight=pd.to_numeric(cleaned.weight,errors="coerce").clip(lower=0)
        f["weight"]=weight; f["log_weight"]=np.log1p(weight)
        for c in ("weight_negative_flag","weight_clipped_flag","weight_missing_flag","market_index_missing_flag",
                  "market_index_same_date_fallback_flag","market_index_interpolation_fallback_flag","market_index_global_fallback_flag"):
            if c in cleaned: f[c]=cleaned[c].fillna(0).astype("int8")
        h=haversine_miles(cleaned); f["haversine_miles"]=h
        f["distance_haversine_ratio"]=np.divide(distance,h,out=np.zeros(len(f),dtype=float),where=h>0)
        f["equipment"]=cleaned.equipment.astype(str)
        date=pd.to_datetime(cleaned.date)
        f["day_of_week"]=date.dt.day_name(); f["is_weekend"]=date.dt.dayofweek.ge(5).astype("int8")
        f["market_index"]=pd.to_numeric(cleaned.market_index,errors="coerce")
        f["market_index_daily"]=pd.to_numeric(cleaned.get("market_index_daily",cleaned.market_index),errors="coerce")
        f["market_index_7d_mean"]=self._time_market(cleaned,include_training_history).to_numpy()
        f["pickup_lat"]=cleaned.pickup_lat; f["pickup_lon"]=cleaned.pickup_lon
        f["delivery_lat"]=cleaned.delivery_lat; f["delivery_lon"]=cleaned.delivery_lon
        f["pickup"]=cleaned.pickup.astype(str); f["delivery"]=cleaned.delivery.astype(str)
        f["lane"]=cleaned.pickup.astype(str)+"->"+cleaned.delivery.astype(str)
        f["unordered_lane"]=["<->".join(sorted((str(a),str(b)))) for a,b in zip(cleaned.pickup,cleaned.delivery)]
        for equip in sorted(cleaned.equipment.astype(str).unique()):
            f[f"equipment_x_log_distance_{equip}"]=f.log_distance*cleaned.equipment.astype(str).eq(equip).astype(float)
        if self.flags.get("quote_signal",False) and "quote_signal" in cleaned:
            f["quote_signal"]=cleaned.quote_signal
        return f

    def _select(self, f: pd.DataFrame) -> pd.DataFrame:
        groups={
            "numeric":["distance","log_distance","short_haul_flag","weight","log_weight","haversine_miles","distance_haversine_ratio","weight_negative_flag","weight_clipped_flag","weight_missing_flag"],
            "equipment":["equipment"],
            "time":["day_of_week","is_weekend"],
            "market":["market_index","market_index_daily","market_index_7d_mean","market_index_missing_flag","market_index_same_date_fallback_flag","market_index_interpolation_fallback_flag","market_index_global_fallback_flag"],
            "geography":["pickup_lat","pickup_lon","delivery_lat","delivery_lon","pickup","delivery","lane","unordered_lane"],
            "target_encodings":["pickup_te","delivery_te","lane_te","unordered_lane_te","target_encoding_fallback_level"],
            "interactions":[c for c in f if c.startswith("equipment_x_log_distance_")],
            "quote_signal":["quote_signal"] if "quote_signal" in f else [],
        }
        cols=[c for group,names in groups.items() if self.flags.get(group,True) for c in names if c in f]
        return f[cols].copy()

    def fit_transform_train(self, cleaned_train: pd.DataFrame, target_rate_per_mile: pd.Series) -> pd.DataFrame:
        """Fit on a training fold and return strictly past-only OOF encodings."""
        if not cleaned_train.index.equals(target_rate_per_mile.index): target_rate_per_mile=target_rate_per_mile.reindex(cleaned_train.index)
        y=pd.to_numeric(target_rate_per_mile,errors="coerce")
        if y.isna().any(): raise ValueError("Training target_rate_per_mile must be complete")
        frame=cleaned_train.copy(); frame["date"]=pd.to_datetime(frame.date)
        self.global_mean_=float(y.mean())
        self.training_daily_market_=self._daily_market(frame).sort_index()
        raw=self._base_features(frame,include_training_history=False)
        enc=pd.DataFrame(index=frame.index,columns=["pickup_te","delivery_te","lane_te","unordered_lane_te","target_encoding_fallback_level"],dtype=float)
        maps={k:{} for k in ("pickup","delivery","lane","unordered_lane")}; emap={}; prior=1.0
        for date,idx in frame.groupby(frame.date.dt.normalize(),sort=True).groups.items():
            for i in idx:
                vals=self._encode_one(frame.loc[i],maps,emap,prior)
                for c,v in vals.items(): enc.loc[i,c]=v
            day=frame.loc[idx]
            dayy=y.loc[idx]
            dmaps,demap,_=self._maps_from_history(day,dayy)
            for name,keyseries in self._keys(day).items():
                for key,(s,n) in dmaps[name].items():
                    olds,oldn=maps[name].get(key,(0.0,0)); maps[name][key]=(olds+s,oldn+n)
            for key,(s,n) in demap.items():
                olds,oldn=emap.get(key,(0.0,0)); emap[key]=(olds+s,oldn+n)
            prior=float(y.loc[frame.date.dt.normalize()<=date].mean())
        self.target_maps_=maps; self.equipment_map_={k:self._smoothed(v,self.global_mean_) for k,v in emap.items()}
        # The fitted full maps store sufficient statistics for smoothing and fallback.
        self.equipment_map_=emap
        self.category_levels_={c:sorted(raw[c].dropna().astype(str).unique().tolist()) for c in ("equipment","day_of_week","pickup","delivery","lane","unordered_lane") if c in raw}
        self.categorical_columns_=[c for c in ("equipment","day_of_week","pickup","delivery","lane","unordered_lane") if c in raw and self._enabled_for(c)]
        full_y=y
        self.target_maps_,self.equipment_map_,_ = self._maps_from_history(frame,full_y)
        self.fitted_=True
        combined=pd.concat([raw,enc],axis=1)
        return self._cast_categories(self._select(combined))

    def _enabled_for(self,c):
        if c=="day_of_week": return self.flags.get("time",True)
        if c in ("pickup","delivery","lane","unordered_lane"): return self.flags.get("geography",True)
        return self.flags.get("equipment",True)

    def _cast_categories(self, f):
        for c in f.columns:
            if c in self.category_levels_:
                f[c]=pd.Categorical(f[c].astype(str),categories=self.category_levels_[c])
        return f

    def transform(self, cleaned_data: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted_: raise RuntimeError("FeatureBuilder must be fit on a training fold first")
        frame=cleaned_data.copy(); frame["date"]=pd.to_datetime(frame.date)
        raw=self._base_features(frame,include_training_history=True)
        enc=[]
        for _,row in frame.iterrows(): enc.append(self._encode_one(row,self.target_maps_,self.equipment_map_,self.global_mean_))
        encoded=pd.DataFrame(enc,index=frame.index)
        return self._cast_categories(self._select(pd.concat([raw,encoded],axis=1)))


def build_features(cleaned_train: pd.DataFrame, y_rpm: pd.Series, cleaned_other: pd.DataFrame,
                   flags: dict[str,bool] | None=None, smoothing: float=20.0):
    """Convenience API returning `(builder, train_features, other_features)`."""
    builder=FeatureBuilder(flags or {},smoothing)
    train_features=builder.fit_transform_train(cleaned_train,y_rpm)
    other_features=builder.transform(cleaned_other)
    return builder,train_features,other_features

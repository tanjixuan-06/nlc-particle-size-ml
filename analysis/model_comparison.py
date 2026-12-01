# -*- coding: utf-8 -*-
"""Compare eight regression model families under two validation protocols.

Protocol A: repeated 5-fold cross-validation within the pooled dataset.
Protocol B: leave-one-study-out extrapolation across all 32 studies.
Hyperparameters are fixed in advance and are not tuned per protocol.
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from common import cv_eval, loo_study

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "data", "nlc_dataset.csv")
FEATS = ["solid_lipid", "liquid_lipid", "surfactant"]

MODELS = {
    "Linear regression": Pipeline([("sc", StandardScaler()), ("m", LinearRegression())]),
    "Ridge (linear)": Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=0.5))]),
    "Ridge + 2nd-degree polynomial": Pipeline([
        ("poly", PolynomialFeatures(2, include_bias=False)),
        ("sc", StandardScaler()),
        ("m", Ridge(alpha=0.5)),
    ]),
    "Random forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=42),
    "Gradient boosting": GradientBoostingRegressor(random_state=42),
    "KNN (k = 5)": Pipeline([("sc", StandardScaler()), ("m", KNeighborsRegressor(5))]),
    "Regression tree": DecisionTreeRegressor(random_state=42),
    "SVR (RBF)": Pipeline([("sc", StandardScaler()), ("m", SVR())]),
}


def main():
    df = pd.read_csv(DATA)
    X = df[FEATS].values.astype(float)
    y = df.particle_size.values.astype(float)
    src = df.source.values
    out = {"n": int(len(df)), "studies": int(df.source.nunique()), "rows": []}
    print("n=%d studies=%d" % (len(df), df.source.nunique()), flush=True)
    header = "%-32s %8s %8s %8s | %10s %10s %8s %8s %6s"
    print(header % ("model", "CVpool", "CVfold", "CVmae", "LOSOmean",
                    "LOSOmed", "LOSOmae", "baseMAE", "neg"), flush=True)
    for name, model in MODELS.items():
        a = cv_eval(X, y, model=model, n_splits=5, n_repeats=3)
        d = loo_study(X, y, src, model=model)
        r = d.r2_nm.values
        row = dict(
            model=name,
            cv_pool_log=float(a["r2_pooled_log"]),
            cv_fold_log=float(a["r2_foldmean_log"]),
            cv_pool_nm=float(a["r2_pooled_nm"]),
            cv_mae=float(a["mae_nm"]),
            loso_mean=float(np.mean(r)),
            loso_median=float(np.median(r)),
            loso_mae=float(d.mae_nm.mean()),
            loso_base=float(d.mae_base.mean()),
            n_neg=int((r < 0).sum()),
            n_folds=int(len(r)),
            loso_min=float(np.min(r)),
            loso_max=float(np.max(r)),
        )
        out["rows"].append(row)
        print("%-32s %+8.3f %+8.3f %8.1f | %+10.1f %+10.2f %8.1f %8.1f %3d/%d"
              % (name, row["cv_pool_log"], row["cv_fold_log"], row["cv_mae"],
                 row["loso_mean"], row["loso_median"], row["loso_mae"],
                 row["loso_base"], row["n_neg"], row["n_folds"]), flush=True)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_comparison.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("saved model_comparison.json")


if __name__ == "__main__":
    main()

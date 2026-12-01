# -*- coding: utf-8 -*-
"""Temporal hold-out validation: train on studies published up to 2021 and test on later studies.

The eight model families are evaluated on identical train/test partitions.
Publication years are taken from the bibliographic records of the 32 studies.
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

from common import CLIP, FEATS3, r2

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "data", "nlc_dataset.csv")
CUTOFF = 2021

YEARS = {
    "Triamcinolone_ARA": 2010, "Linalool": 2016, "Telmisartan": 2018,
    "Silymarin": 2018, "Triamcinolone": 2018, "Ketoconazole": 2019,
    "Luteolin": 2020, "Atazanavir": 2020, "EllagicAcid": 2021,
    "Apixaban": 2023, "CBD": 2024, "Simvastatin": 2025, "Carvacrol": 2025,
    "Astaxanthin": 2025, "Pirfenidone": 2026, "DXM_Eye": 2019, "FLB": 2020,
    "Butenafine": 2021, "Ribociclib": 2022, "Raloxifene_NRG": 2022,
    "NTG": 2021, "Atomoxetine": 2023, "Tacrolimus": 2023, "DTX": 2024,
    "Tizanidine": 2025, "AKBA": 2025, "Tocopherol": 2025,
    "Cu(II)-complex": 2017, "Palmarosa-EO": 2021, "Dexibuprofen": 2022,
    "Trans-Resveratrol": 2024, "Curcumin+Resveratrol": 2026,
}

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
    missing = sorted(set(df.source.unique()) - set(YEARS))
    assert not missing, missing
    df["year"] = df.source.map(YEARS)
    tr, te = df[df.year <= CUTOFF], df[df.year > CUTOFF]
    Xtr, Xte = tr[FEATS3].values.astype(float), te[FEATS3].values.astype(float)
    ytr, yte = tr.particle_size.values.astype(float), te.particle_size.values.astype(float)
    baseline = float(np.median(ytr))
    print("train: %d runs / %d studies (%d-%d)"
          % (len(tr), tr.source.nunique(), YEARS and tr.year.min(), CUTOFF))
    print("test : %d runs / %d studies (%d-%d)"
          % (len(te), te.source.nunique(), CUTOFF + 1, te.year.max()))
    print("naive baseline (median of training = %.1f nm): MAE %.1f nm"
          % (baseline, float(np.mean(np.abs(yte - baseline)))))

    rows = []
    for name, model in MODELS.items():
        model.fit(Xtr, np.log1p(ytr))
        pred = np.clip(np.expm1(model.predict(Xte)), *CLIP)
        per = []
        for s in sorted(te.source.unique()):
            m = te.source.values == s
            per.append(r2(yte[m], pred[m]))
        rows.append(dict(
            model=name,
            r2=float(r2(yte, pred)),
            mae=float(np.mean(np.abs(yte - pred))),
            d_mae=float(np.mean(np.abs(yte - pred)) - np.mean(np.abs(yte - baseline))),
            n_neg=int(sum(v < 0 for v in per)),
            n_folds=len(per),
        ))
        r = rows[-1]
        print("%-32s R2=%+8.3f MAE=%6.1f dMAE=%+6.1f neg=%d/%d"
              % (name, r["r2"], r["mae"], r["d_mae"], r["n_neg"], r["n_folds"]))

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temporal_validation.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dict(cutoff=CUTOFF, n_train=len(tr), n_test=len(te),
                       baseline=baseline, rows=rows), f, indent=1)
    print("saved temporal_validation.json")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Leave-one-lipid-out extrapolation for the two largest solid-lipid cohorts.

All formulations with the target lipid are held out and the model is fitted on
the remainder. Both pooled MAE and the study-equal-weight MAE (arithmetic mean
of per-study MAEs) are reported against a training-median baseline.
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data", "nlc_dataset.csv")
FEATS = ["solid_lipid", "liquid_lipid", "surfactant"]


def fit_predict(train, test):
    model = Pipeline([
        ("poly", PolynomialFeatures(2, include_bias=False)),
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=0.5)),
    ])
    model.fit(train[FEATS].values.astype(float),
              np.log1p(train["particle_size"].values.astype(float)))
    return np.clip(np.expm1(model.predict(test[FEATS].values.astype(float))), 10.0, 2000.0)


def main():
    df = pd.read_csv(DATA)
    rows = []
    for lipid in ["GMS", "Precirol ATO 5"]:
        te, tr = df[df.lipid_name == lipid], df[df.lipid_name != lipid]
        y = te["particle_size"].values.astype(float)
        pred = fit_predict(tr, te)
        const = float(np.median(tr["particle_size"].values))
        eq_m, eq_b = [], []
        for s in sorted(te.source.unique()):
            sub = te[te.source == s]
            yy = sub["particle_size"].values.astype(float)
            ps = fit_predict(tr, sub)
            eq_m.append(float(mean_absolute_error(yy, ps)))
            eq_b.append(float(mean_absolute_error(yy, np.full_like(yy, const))))
        row = dict(lipid=lipid, n_train=len(tr), n_test=len(te),
                   n_test_studies=int(te.source.nunique()),
                   r2=float(r2_score(y, pred)),
                   mae_model=float(mean_absolute_error(y, pred)),
                   mae_baseline=float(mean_absolute_error(y, np.full_like(y, const))),
                   mae_model_equal_weight=float(np.mean(eq_m)),
                   mae_baseline_equal_weight=float(np.mean(eq_b)))
        rows.append(row)
        print("%-16s n_te=%3d studies=%2d R2=%+.3f pooled MAE=%.1f (base %.1f) "
              "equal-weight MAE=%.1f (base %.1f)"
              % (lipid, len(te), te.source.nunique(), row["r2"],
                 row["mae_model"], row["mae_baseline"],
                 row["mae_model_equal_weight"], row["mae_baseline_equal_weight"]))
    path = os.path.join(HERE, "lipid_extrapolation.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)
    print("saved lipid_extrapolation.json")


if __name__ == "__main__":
    main()

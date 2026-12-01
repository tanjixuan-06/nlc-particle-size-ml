# -*- coding: utf-8 -*-
"""Between-study heterogeneity of composition-size slopes.

Per-study ordinary least-squares coefficients on log1p(size) are combined with
a DerSimonian-Laird random-effects meta-analysis to quantify the inconsistency
(I2) of each composition slope across the 32 studies.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

from common import FEATS3, SEED

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data", "nlc_dataset.csv")
LABELS = {"solid_lipid": "solid lipid",
          "liquid_lipid": "liquid lipid",
          "surfactant": "surfactant"}


def der_simonian_laird(effects, variances):
    w = 1.0 / np.asarray(variances, float)
    k = len(w)
    mean_fixed = float(np.sum(w * effects) / np.sum(w))
    q = float(np.sum(w * (effects - mean_fixed) ** 2))
    c = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    tau2 = max(0.0, (q - (k - 1)) / c)
    w_re = 1.0 / (np.asarray(variances, float) + tau2)
    mean_re = float(np.sum(w_re * effects) / np.sum(w_re))
    se = float(np.sqrt(1.0 / np.sum(w_re)))
    return dict(pooled=mean_re, se=se, ci=[mean_re - 1.96 * se, mean_re + 1.96 * se],
                q=q, p=float(1 - stats.chi2.cdf(q, k - 1)),
                i2=float(max(0.0, (q - (k - 1)) / q) * 100) if q > 0 else 0.0,
                tau2=tau2, k=k)


def main():
    df = pd.read_csv(DATA)
    df["ylog"] = np.log1p(df.particle_size.astype(float))
    out = {}
    for feat in FEATS3:
        effects, variances = [], []
        for s in sorted(df.source.unique()):
            sub = df[df.source == s]
            if len(sub) < 8:
                continue
            x = sub[feat].values.astype(float)
            if np.ptp(x) < 1e-12:
                continue
            design = np.column_stack([np.ones(len(sub)), x])
            yv = sub.ylog.values.astype(float)
            beta, *_ = np.linalg.lstsq(design, yv, rcond=None)
            resid = yv - design @ beta
            sigma2 = float(resid @ resid / (len(sub) - 2))
            effects.append(beta[1])
            variances.append(sigma2 * float(np.linalg.inv(design.T @ design)[1, 1]))
        result = der_simonian_laird(np.array(effects), np.array(variances))
        out[LABELS[feat]] = result
        print("%-14s pooled=%+.4f CI [%+.4f, %+.4f] Q=%.1f p=%.3g I2=%.1f%% tau2=%.4f k=%d"
              % (LABELS[feat], result["pooled"], result["ci"][0], result["ci"][1],
                 result["q"], result["p"], result["i2"], result["tau2"], result["k"]))
    path = os.path.join(HERE, "slope_heterogeneity.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("saved slope_heterogeneity.json")


if __name__ == "__main__":
    main()

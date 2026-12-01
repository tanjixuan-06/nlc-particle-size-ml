# -*- coding: utf-8 -*-
"""Unconditional intraclass correlation for the particle-size endpoint.

A random-intercept mixed model on log1p(size) gives ICC = tau2/(tau2+sigma2).
Uncertainty is estimated by resampling studies as clusters: each drawn copy of
a study receives its own group key, so it forms an independent cluster.
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from common import SEED

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data", "nlc_dataset.csv")
N_BOOT = int(os.environ.get("N_BOOT", 2000))
warnings.filterwarnings("ignore")


def icc_of(frame):
    fit = smf.mixedlm("y ~ 1", frame, groups=frame["source"]).fit(reml=True)
    tau2 = float(fit.cov_re.iloc[0, 0])
    sigma2 = float(fit.scale)
    return tau2 / (tau2 + sigma2)


def cluster_bootstrap(frame, seed):
    studies = list(frame.source.unique())
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(N_BOOT):
        pick = rng.choice(studies, len(studies), replace=True)
        parts = []
        for i, s in enumerate(pick):
            chunk = frame[frame.source == s].copy()
            chunk["source"] = "%s#%d" % (s, i)
            parts.append(chunk)
        try:
            values.append(icc_of(pd.concat(parts)))
        except Exception:
            pass
    return values


def main():
    df = pd.read_csv(DATA)
    df["y"] = np.log1p(df.particle_size.astype(float))
    estimate = float(icc_of(df))
    boots = cluster_bootstrap(df, SEED)
    ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    print("n=%d studies=%d  ICC=%.3f  95%% CI [%.3f, %.3f]  resamples=%d"
          % (len(df), df.source.nunique(), estimate, ci[0], ci[1], len(boots)))

    # Same specification after removing the retracted study.
    without = df[df.source != "FLB"]
    e2 = float(icc_of(without))
    b2 = cluster_bootstrap(without, SEED)
    ci2 = [float(np.percentile(b2, 2.5)), float(np.percentile(b2, 97.5))]
    print("excluding retracted study: n=%d studies=%d ICC=%.3f CI [%.3f, %.3f]"
          % (len(without), without.source.nunique(), e2, ci2[0], ci2[1]))

    path = os.path.join(HERE, "icc_analysis.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dict(icc=estimate, ci=ci,
                       excluding_retracted=dict(icc=e2, ci=ci2)), f, indent=1)
    print("saved icc_analysis.json")


if __name__ == "__main__":
    main()

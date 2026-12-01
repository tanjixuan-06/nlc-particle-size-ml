# -*- coding: utf-8 -*-
"""m-point local calibration under leave-one-study-out extrapolation.

For each held-out study the global model is fitted without any of its records.
In each of 2000 repetitions, m pilot runs are drawn without replacement, the
log-scale offset is estimated on those runs, and the remaining runs are scored.
The m value is capped at n - 3 so that at least three runs remain for scoring.
All aggregates give one vote per study. A study-level cluster bootstrap gives
95% confidence intervals for the MAE difference against the naive baseline.
"""
import json
import os

import numpy as np
import pandas as pd

from common import CLIP, FEATS3, SEED, make_model

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data", "nlc_dataset.csv")
N_REP = int(os.environ.get("N_REP", 2000))
N_BOOT = 2000
M_LIST = (1, 2, 3, 5, 8)


def main():
    df = pd.read_csv(DATA)
    X = df[FEATS3].values.astype(float)
    yraw = df["particle_size"].astype(float).values
    src = df["source"].values
    rng = np.random.default_rng(SEED)

    rows = []
    for s in sorted(np.unique(src)):
        te, tr = src == s, src != s
        if tr.sum() < 10 or te.sum() < 3:
            continue
        model = make_model()
        model.fit(X[tr], np.log1p(yraw[tr]))
        p_log = model.predict(X[te])
        y_nm = yraw[te]
        naive = float(np.median(yraw[tr]))
        n = len(y_nm)
        row = dict(study=s, n=int(n),
                   mae_model=float(np.mean(np.abs(y_nm - np.clip(np.expm1(p_log), *CLIP)))),
                   mae_naive=float(np.mean(np.abs(y_nm - naive))))
        for m in M_LIST:
            kk = min(m, n - 3)
            kk = max(1, kk)
            maes = np.empty(N_REP)
            for r in range(N_REP):
                idx = rng.choice(n, size=kk, replace=False)
                mask = np.ones(n, dtype=bool)
                mask[idx] = False
                delta = float(np.median(np.log1p(y_nm[idx]) - p_log[idx]))
                p_adj = np.clip(np.expm1(p_log[mask] + delta), *CLIP)
                maes[r] = float(np.mean(np.abs(y_nm[mask] - p_adj)))
            row["m%d" % m] = float(maes.mean())
        rows.append(row)
    base = pd.DataFrame(rows)
    assert len(base) == 32, len(base)
    print("global=%.1f naive=%.1f" % (base.mae_model.mean(), base.mae_naive.mean()))

    naive_eqw = float(base["mae_naive"].mean())
    out = []
    for m in M_LIST:
        col = "m%d" % m
        eqw = float(base[col].mean())
        diff = (base[col] - base["mae_naive"]).values
        boot = np.array([np.mean(rng.choice(diff, len(diff), replace=True)) for _ in range(N_BOOT)])
        ci = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
        out.append(dict(m=m, mae_eqw=eqw, delta_vs_naive=eqw - naive_eqw,
                        delta_lo=ci[0], delta_hi=ci[1],
                        gain_pct=100.0 * (naive_eqw - eqw) / naive_eqw))
        print("m=%d  MAE=%.1f  delta=%.1f [%.1f, %.1f]  gain=%.1f%%"
              % (m, eqw, eqw - naive_eqw, ci[0], ci[1], out[-1]["gain_pct"]))
    path = os.path.join(HERE, "calibration.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dict(global_eqw=float(base.mae_model.mean()),
                       naive_eqw=naive_eqw, calibration=out), f, indent=1)
    print("saved calibration.json")


if __name__ == "__main__":
    main()

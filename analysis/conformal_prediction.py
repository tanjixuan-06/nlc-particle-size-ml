# -*- coding: utf-8 -*-
"""Transfer of split-conformal prediction intervals across validation partitions.

Intervals are calibrated on out-of-fold residuals from repeated 5-fold CV
(nominal 90%) and then evaluated under random 5-fold, leave-one-study-out and
temporal hold-out partitions. The widening factor needed to restore nominal
coverage is reported for each partition.
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, RepeatedKFold

from common import FEATS3, make_model, r2

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data", "nlc_dataset.csv")
ALPHA = 0.10
NN_K = 5
EPS = 1e-3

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


def q_conf(scores, alpha=ALPHA):
    n = len(scores)
    k = min(int(np.ceil((n + 1) * (1 - alpha))), n)
    return float(np.sort(scores)[k - 1])


def nn_sigma(x, Xcal, rcal, exclude_self=False):
    d2 = np.sum((Xcal - x) ** 2, axis=1)
    idx = np.argsort(d2)
    if exclude_self:
        idx = idx[1:]
    return float(np.median(np.abs(rcal[idx[:NN_K]]))) + EPS


def evaluate(X, ylog, tr, te, Xcal, rcal, q, kind):
    model = make_model().fit(X[tr], ylog[tr])
    pred = model.predict(X[te])
    resid = ylog[te] - pred
    if kind == "sym":
        coverage = float(np.mean(np.abs(resid) <= q))
        width = float(np.mean((np.expm1(pred + q) - np.expm1(pred - q))))
        ratio = q_conf(np.abs(resid)) / q
    else:
        sig = np.array([nn_sigma(x, Xcal, rcal) for x in X[te]])
        coverage = float(np.mean(np.abs(resid) <= q * sig))
        width = float(np.mean(np.expm1(pred + q * sig) - np.expm1(pred - q * sig)))
        ratio = q_conf(np.abs(resid) / sig) / q
    return dict(coverage=coverage, width_nm=width, q_ratio=float(ratio),
                n_test=int(len(te)), r2_log=float(r2(ylog[te], pred)))


def main():
    df = pd.read_csv(DATA)
    X = df[FEATS3].to_numpy(float)
    ylog = np.log1p(df.particle_size.to_numpy(float))
    src = df.source.to_numpy()
    yr = df.source.map(YEARS).to_numpy()
    assert pd.notna(yr).all()

    residuals, cal_X = [], []
    for tr, te in RepeatedKFold(n_splits=5, n_repeats=3, random_state=42).split(X):
        model = make_model().fit(X[tr], ylog[tr])
        residuals.append(ylog[te] - model.predict(X[te]))
        cal_X.append(X[te])
    rcal = np.concatenate(residuals)
    Xcal = np.concatenate(cal_X)
    sig_cal = np.array([nn_sigma(x, Xcal, rcal, exclude_self=True) for x in Xcal])
    q_sym = q_conf(np.abs(rcal))
    q_nrm = q_conf(np.abs(rcal) / sig_cal)
    print("calibration scores: n=%d q_sym=%.4f q_normalized=%.4f"
          % (len(rcal), q_sym, q_nrm))

    out = {"alpha": ALPHA, "n_calibration": len(rcal),
           "q_sym": q_sym, "q_normalized": q_nrm}

    for kind, q in (("sym", q_sym), ("normalized", q_nrm)):
        kf = KFold(5, shuffle=True, random_state=43)
        rows = [evaluate(X, ylog, tr, te, Xcal, rcal, q, kind) for tr, te in kf.split(X)]
        cov = float(np.mean([r_["coverage"] for r_ in rows]))
        wid = float(np.mean([r_["width_nm"] for r_ in rows]))
        out["random_" + kind] = dict(coverage=cov, width_nm=wid)
        print("random 5-fold [%s]: coverage=%.1f%% width=%.1f nm"
              % (kind, 100 * cov, wid))
        if kind == "sym":
            assert abs(cov - 0.90) <= 0.02, cov

        covs, widths, pooled_res = [], [], []
        for s in np.unique(src):
            te, tr = src == s, src != s
            if tr.sum() < 10 or te.sum() < 3:
                continue
            e = evaluate(X, ylog, tr, te, Xcal, rcal, q, kind)
            covs.append(e["coverage"])
            widths.append(e["width_nm"])
            model = make_model().fit(X[tr], ylog[tr])
            pooled_res.append(ylog[te] - model.predict(X[te]))
        pooled = np.concatenate(pooled_res)
        cov_loso = float(np.mean(np.abs(pooled) <= q))
        ratio = q_conf(np.abs(pooled)) / q
        out["loso_" + kind] = dict(coverage=cov_loso,
                                   study_mean_coverage=float(np.mean(covs)),
                                   width_nm=float(np.mean(widths)), q_ratio=ratio)
        print("LOSO [%s]: row coverage=%.1f%% width=%.1f nm widening x%.2f"
              % (kind, 100 * cov_loso, np.mean(widths), ratio))

        tr, te = yr <= 2021, yr > 2021
        e = evaluate(X, ylog, tr, te, Xcal, rcal, q, kind)
        out["temporal_" + kind] = e
        print("temporal [%s]: coverage=%.1f%% width=%.1f nm widening x%.2f"
              % (kind, 100 * e["coverage"], e["width_nm"], e["q_ratio"]))

    path = os.path.join(HERE, "conformal_prediction.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("saved conformal_prediction.json")


if __name__ == "__main__":
    main()

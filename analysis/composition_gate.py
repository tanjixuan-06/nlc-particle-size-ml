# -*- coding: utf-8 -*-
"""Composition-domain overlap gate for deciding whether to deploy a global model.

The gate uses only information available at deployment time (feature-space
overlap between a new study and the training pool); it never uses test labels.
Two thresholds are examined: exhaustive grid search (descriptive) and nested
leave-one-study-out selection (the reported result). Study-equal-weight MAE is
the primary aggregate, with pooled MAE and the paired cluster-bootstrap gain
against always deploying the global model as supporting statistics.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.covariance import LedoitWolf

from common import CLIP, FEATS3, SEED, loo_study, make_model

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data", "nlc_dataset.csv")


def box_frac(Bj, Btr):
    """Fraction of each held-out feature range covered by the training range."""
    fractions = []
    for d in range(Bj.shape[1]):
        lo_j, hi_j = Bj[:, d].min(), Bj[:, d].max()
        lo_t, hi_t = Btr[:, d].min(), Btr[:, d].max()
        span = hi_j - lo_j
        if span <= 1e-12:
            fractions.append(1.0 if lo_t - 1e-12 <= lo_j <= hi_t + 1e-12 else 0.0)
        else:
            fractions.append(max(0.0, min(hi_j, hi_t) - max(lo_j, lo_t)) / span)
    return float(np.prod(fractions))


def gated_stats(tau, rows, metric="IoU"):
    """Deploy the model where overlap is high (or Mahalanobis distance is low)."""
    col = metric
    deploy = rows[col] >= tau if metric == "IoU" else rows[col] <= tau
    mae = np.where(deploy, rows["mae_nm"], rows["mae_base"])
    n = rows["n"].values.astype(float)
    return dict(tau=float(tau), n_deploy=int(deploy.sum()),
                mae_eqw=float(np.mean(mae)),
                mae_pooled=float((mae * n).sum() / n.sum()),
                mae_median=float(np.median(mae)),
                mae_iqr=[float(np.percentile(mae, 25)), float(np.percentile(mae, 75))])


def main():
    df = pd.read_csv(DATA)
    X = df[FEATS3].values.astype(float)
    yraw = df.particle_size.astype(float).values
    src = df.source.values
    studies = list(np.unique(src))

    base = loo_study(X, yraw, src)
    assert len(base) == 32
    anchor_global = float(base["mae_nm"].mean())
    anchor_naive = float(base["mae_base"].mean())
    print("[anchor] equal-weight global MAE=%.1f naive=%.1f"
          % (anchor_global, anchor_naive))

    ious, mds = {}, {}
    for s in studies:
        te, tr = src == s, src != s
        ious[s] = box_frac(X[te], X[tr])
        lw = LedoitWolf().fit(X[tr])
        diff = X[te].mean(axis=0) - X[tr].mean(axis=0)
        mds[s] = float(np.sqrt(max(diff @ lw.precision_ @ diff, 0.0)))
    base["IoU"] = base["study"].map(ious)
    base["MD"] = base["study"].map(mds)
    base["dMAE"] = base["mae_nm"] - base["mae_base"]
    rho_iou, p_iou = spearmanr(base["IoU"], base["dMAE"])
    rho_md, p_md = spearmanr(base["MD"], base["dMAE"])
    print("[assoc] Spearman(IoU,dMAE)=%.3f p=%.4f | Spearman(MD,dMAE)=%.3f p=%.4f"
          % (rho_iou, p_iou, rho_md, p_md))

    taus = sorted(set([round(float(x), 3) for x in np.linspace(0, 1, 21)] +
                      [round(float(q), 3) for q in np.unique(base["IoU"])]))
    scan = [gated_stats(t, base) for t in taus]
    best = min(scan, key=lambda g: g["mae_eqw"])
    print("[grid] best tau=%.3f mae_eqw=%.1f n_deploy=%d"
          % (best["tau"], best["mae_eqw"], best["n_deploy"]))

    dec, tau_b = [], []
    for i in range(len(base)):
        others = base.drop(index=i)
        best_i = min([gated_stats(t, others) for t in taus], key=lambda g: g["mae_eqw"])
        tau_b.append(best_i["tau"])
        dec.append(bool(base.iloc[i]["IoU"] >= best_i["tau"]))
    mae_b = np.where(dec, base["mae_nm"], base["mae_base"])
    n = base["n"].values.astype(float)
    gated = dict(mae_eqw=float(np.mean(mae_b)),
                 mae_pooled=float((mae_b * n).sum() / n.sum()),
                 mae_median=float(np.median(mae_b)),
                 n_deploy=int(np.sum(dec)))
    print("[nested] mae_eqw=%.1f pooled=%.1f median=%.1f n_deploy=%d/32"
          % (gated["mae_eqw"], gated["mae_pooled"], gated["mae_median"], gated["n_deploy"]))

    mae_o = np.minimum(base["mae_nm"], base["mae_base"])
    oracle = dict(mae_eqw=float(mae_o.mean()),
                  mae_pooled=float((mae_o * n).sum() / n.sum()))
    print("[oracle] eqw=%.1f pooled=%.1f" % (oracle["mae_eqw"], oracle["mae_pooled"]))

    dec_md = []
    for i in range(len(base)):
        others = base.drop(index=i)
        grid_md = [round(float(q), 3) for q in np.quantile(others["MD"], np.linspace(0, 0.9, 10))]
        best_i = min([gated_stats(t, others, "MD") for t in grid_md],
                     key=lambda g: g["mae_eqw"])
        dec_md.append(bool(base.iloc[i]["MD"] <= best_i["tau"]))
    print("[nested MD] mae_eqw=%.1f n_deploy=%d"
          % (float(np.mean(np.where(dec_md, base["mae_nm"], base["mae_base"]))),
             int(np.sum(dec_md))))

    rng = np.random.default_rng(SEED)
    gains, gains_pool = [], []
    for _ in range(2000):
        pick = rng.integers(0, 32, 32)
        n_b = n[pick]
        gains.append(float(mae_b[pick].mean() - base["mae_nm"].values[pick].mean()))
        gains_pool.append(float((mae_b[pick] * n_b).sum() / n_b.sum()
                                - (base["mae_nm"].values[pick] * n_b).sum() / n_b.sum()))
    ci_eqw = [float(np.percentile(gains, 2.5)), float(np.percentile(gains, 97.5))]
    ci_pool = [float(np.percentile(gains_pool, 2.5)), float(np.percentile(gains_pool, 97.5))]
    print("[bootstrap] paired gain eqw CI [%.1f, %.1f] | pooled CI [%.1f, %.1f]"
          % (ci_eqw[0], ci_eqw[1], ci_pool[0], ci_pool[1]))

    out = dict(anchors=dict(global_eqw=anchor_global, naive_eqw=anchor_naive),
               assoc=dict(spearman_iou=[float(rho_iou), float(p_iou)],
                          spearman_md=[float(rho_md), float(p_md)]),
               grid_best=best, gated=gated, oracle=oracle,
               bootstrap=dict(ci_gain_eqw=ci_eqw, ci_gain_pooled=ci_pool))
    path = os.path.join(HERE, "composition_gate.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("saved composition_gate.json")


if __name__ == "__main__":
    main()

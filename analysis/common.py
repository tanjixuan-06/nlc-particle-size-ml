# -*- coding: utf-8 -*-
"""Shared data loading, model definition and evaluation metrics.

Conventions used by every analysis in this archive:

* Models are fitted on log1p(particle size) and predictions are transformed
  back with expm1 and clipped to [10, 2000] nm.
* R2 is reported both in log space and in nm space; pooled R2 concatenates all
  out-of-fold predictions, whereas per-fold R2 averages the fold-wise values.
* Cross-validation uses repeated 5-fold splits with a fixed seed.
"""
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data", "nlc_dataset.csv")

CLIP = (10.0, 2000.0)
FEATS3 = ["solid_lipid", "liquid_lipid", "surfactant"]
FEATS4 = FEATS3 + ["solid_lipid_type"]
SEED = 42


def load():
    """Return the harmonised dataset (32 studies, 524 formulation-size records)."""
    return pd.read_csv(DATA)


def make_model(alpha=0.5, degree=2):
    """Ridge regression on standardised polynomial features."""
    return Pipeline([
        ("poly", PolynomialFeatures(degree, include_bias=False)),
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=alpha)),
    ])


def r2(observed, predicted):
    """Coefficient of determination; returns NaN for a constant target."""
    observed = np.asarray(observed, float)
    predicted = np.asarray(predicted, float)
    ss_res = float(np.sum((observed - predicted) ** 2))
    ss_tot = float(np.sum((observed - observed.mean()) ** 2))
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def cv_eval(X, yraw, model=None, n_splits=5, n_repeats=3, seed=SEED, logy=True):
    """Repeated cross-validation with pooled and per-fold metrics.

    Returns log-space and nm-space R2 (pooled and fold-averaged), the nm-space
    MAE, and the list of per-fold nm-space R2 values.
    """
    model = make_model() if model is None else model
    ylog = np.log1p(yraw) if logy else np.asarray(yraw, float)
    cv = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    lt, lp, ltn, lpn, mae = [], [], [], [], []
    fold_r2_nm, fold_r2_log = [], []
    for tr, te in cv.split(X):
        model.fit(X[tr], ylog[tr])
        p_log = model.predict(X[te])
        p_nm = np.clip(np.expm1(p_log), *CLIP) if logy else np.clip(p_log, *CLIP)
        t_nm = yraw[te]
        lt.append(ylog[te])
        lp.append(p_log)
        ltn.append(t_nm)
        lpn.append(p_nm)
        mae.append(float(np.mean(np.abs(t_nm - p_nm))))
        fold_r2_nm.append(r2(t_nm, p_nm))
        fold_r2_log.append(r2(ylog[te], p_log))
    return dict(
        r2_pooled_log=r2(np.concatenate(lt), np.concatenate(lp)),
        r2_pooled_nm=r2(np.concatenate(ltn), np.concatenate(lpn)),
        r2_foldmean_log=float(np.mean(fold_r2_log)),
        r2_foldmean_nm=float(np.mean(fold_r2_nm)),
        r2_fold_nm=fold_r2_nm,
        mae_nm=float(np.mean(mae)),
    )


def loo_study(X, yraw, src, model=None, logy=True, min_tr=10, min_te=3, only=None):
    """Leave-one-study-out extrapolation, returning one row per held-out study."""
    model = make_model() if model is None else model
    ylog = np.log1p(yraw) if logy else np.asarray(yraw, float)
    rows = []
    for s in np.unique(src):
        if only is not None and s not in only:
            continue
        te = src == s
        tr = ~te
        if tr.sum() < min_tr or te.sum() < min_te:
            continue
        model.fit(X[tr], ylog[tr])
        p_log = model.predict(X[te])
        p_nm = np.clip(np.expm1(p_log), *CLIP) if logy else np.clip(p_log, *CLIP)
        t_nm = yraw[te]
        rows.append(dict(
            study=s,
            n=int(te.sum()),
            mean_size=float(np.mean(t_nm)),
            r2_nm=r2(t_nm, p_nm),
            r2_log=r2(ylog[te], p_log),
            mae_nm=float(np.mean(np.abs(t_nm - p_nm))),
            mae_base=float(np.mean(np.abs(t_nm - np.mean(yraw[tr])))),
        ))
    return pd.DataFrame(rows)

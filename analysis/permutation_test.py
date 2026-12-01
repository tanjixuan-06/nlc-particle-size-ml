# -*- coding: utf-8 -*-
"""Within-study permutation test of the apparent cross-validation R2.

Three null models are compared under the same repeated 5-fold protocol:
shuffling the target globally, shuffling it within studies, and shuffling the
feature rows within studies. The within-study target shuffle is the primary
control because it preserves between-study differences.
"""
import json
import os

import numpy as np
import pandas as pd

from common import FEATS3, SEED, make_model, r2

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data", "nlc_dataset.csv")
N_PERM = int(os.environ.get("N_PERM", 1000))


def cv_pooled_r2(X, ylog, n_splits=5, n_repeats=3, seed=SEED):
    rng = np.random.default_rng(seed)
    truth, preds = [], []
    for _ in range(n_repeats):
        idx = rng.permutation(len(ylog))
        folds = np.array_split(idx, n_splits)
        for k in range(n_splits):
            te = folds[k]
            tr = np.concatenate([folds[j] for j in range(n_splits) if j != k])
            model = make_model()
            model.fit(X[tr], ylog[tr])
            truth.append(ylog[te])
            preds.append(model.predict(X[te]))
    return float(r2(np.concatenate(truth), np.concatenate(preds)))


def main():
    df = pd.read_csv(DATA)
    X = df[FEATS3].values.astype(float)
    ylog = np.log1p(df.particle_size.values.astype(float))
    src = df.source.values
    groups = [np.where(src == s)[0] for s in np.unique(src)]
    observed = cv_pooled_r2(X, ylog)
    print("n=%d studies=%d  observed pooled CV R2(log)=%+.4f"
          % (len(df), df.source.nunique(), observed))

    rng = np.random.default_rng(SEED)
    results = {"observed": observed, "n_permutations": N_PERM}

    def summarise(null, name, label):
        p = float((np.sum(null >= observed) + 1) / (N_PERM + 1))
        results[name] = dict(mean=float(null.mean()), sd=float(null.std()),
                             p95=float(np.percentile(null, 95)), p=p)
        print("%s: mean=%+.4f sd=%.4f p95=%+.4f p=%.4f"
              % (label, null.mean(), null.std(), np.percentile(null, 95), p))

    null = np.array([cv_pooled_r2(X, rng.permutation(ylog)) for _ in range(N_PERM)])
    summarise(null, "global", "global shuffle    ")

    def shuffle_within(values):
        out = values.copy()
        for g in groups:
            out[g] = rng.permutation(out[g])
        return out

    null = np.array([cv_pooled_r2(X, shuffle_within(ylog)) for _ in range(N_PERM)])
    summarise(null, "within_study", "within-study y    ")

    def shuffle_X(Xm):
        out = Xm.copy()
        for g in groups:
            out[g] = out[g][rng.permutation(len(g))]
        return out

    null = np.array([cv_pooled_r2(shuffle_X(X), ylog) for _ in range(N_PERM)])
    summarise(null, "feature_shuffle", "within-study X    ")
    print("identity share = %.1f%%"
          % (100.0 * results["feature_shuffle"]["mean"] / observed))

    path = os.path.join(HERE, "permutation_test.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    print("saved permutation_test.json")


if __name__ == "__main__":
    main()

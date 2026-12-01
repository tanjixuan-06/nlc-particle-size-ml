# -*- coding: utf-8 -*-
"""Estimate the upper bound on achievable R2 from reporting noise.

Two estimators of the irreducible variance are used: (i) within-group variance
of replicate formulations sharing the same study and three-component
combination, and (ii) the standard deviations reported with the measurements.
Both are evaluated in nm and log1p space and converted into R2 ceilings.
"""
import json
import os
import warnings

import numpy as np
import pandas as pd

from common import SEED

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data", "nlc_dataset.csv")
warnings.filterwarnings("ignore")


def main():
    df = pd.read_csv(DATA)
    y_nm = df.particle_size.astype(float).values
    y_log = np.log1p(y_nm)
    key = ["source", "solid_lipid", "liquid_lipid", "surfactant"]
    grouped = df.groupby(key)
    sizes = grouped.size()
    dups = sizes[sizes >= 2].index

    ss_nm = ss_log = 0.0
    dof = 0
    for k in dups:
        idx = grouped.groups[k]
        v_nm, v_log = y_nm[idx], y_log[idx]
        ss_nm += float(np.sum((v_nm - v_nm.mean()) ** 2))
        ss_log += float(np.sum((v_log - v_log.mean()) ** 2))
        dof += len(idx) - 1
    var_w_nm, var_w_log = ss_nm / dof, ss_log / dof
    var_t_nm, var_t_log = float(np.var(y_nm, ddof=1)), float(np.var(y_log, ddof=1))
    ceil_nm_1 = 1.0 - var_w_nm / var_t_nm
    ceil_log_1 = 1.0 - var_w_log / var_t_log
    print("replicate groups=%d rows=%d df=%d" % (len(dups), int(sizes[sizes >= 2].sum()), dof))
    print("within variance: nm=%.4f log=%.6f" % (var_w_nm, var_w_log))
    print("ceiling (replicates): R2_nm=%.4f R2_log=%.4f" % (ceil_nm_1, ceil_log_1))

    rng = np.random.default_rng(SEED)
    groups = [np.asarray(grouped.groups[k]) for k in dups]
    bs_nm, bs_log = [], []
    for _ in range(2000):
        pick = rng.integers(0, len(groups), len(groups))
        s_n = s_l = 0.0
        d = 0
        for i in pick:
            idx = groups[i]
            s_n += float(np.sum((y_nm[idx] - y_nm[idx].mean()) ** 2))
            s_l += float(np.sum((y_log[idx] - y_log[idx].mean()) ** 2))
            d += len(idx) - 1
        if d > 0:
            bs_nm.append(1.0 - (s_n / d) / var_t_nm)
            bs_log.append(1.0 - (s_l / d) / var_t_log)
    ci_nm = [float(np.percentile(bs_nm, 2.5)), float(np.percentile(bs_nm, 97.5))]
    ci_log = [float(np.percentile(bs_log, 2.5)), float(np.percentile(bs_log, 97.5))]
    print("ceiling R2_log 95%% CI [%.4f, %.4f]" % (ci_log[0], ci_log[1]))

    sd = df.size_sd.astype(float)
    mask = sd.notna() & (sd > 0)
    var_rep_nm = float(np.mean(sd[mask].values ** 2))
    var_rep_log = float(np.mean((sd[mask].values / (1.0 + y_nm[mask])) ** 2))
    ceil_nm_2 = 1.0 - var_rep_nm / var_t_nm
    ceil_log_2 = 1.0 - var_rep_log / var_t_log
    print("reported SD available: %d/%d rows" % (int(mask.sum()), len(df)))
    print("ceiling (reported SD): R2_nm=%.4f R2_log=%.4f" % (ceil_nm_2, ceil_log_2))

    path = os.path.join(HERE, "noise_ceiling.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dict(replicates=dict(n_groups=len(dups), n_rows=int(sizes[sizes >= 2].sum()),
                                       ceiling_nm=ceil_nm_1, ceiling_log=ceil_log_1,
                                       ci_log=ci_log),
                       reported_sd=dict(n_rows=int(mask.sum()),
                                        ceiling_nm=ceil_nm_2, ceiling_log=ceil_log_2)), f, indent=1)
    print("saved noise_ceiling.json")


if __name__ == "__main__":
    main()

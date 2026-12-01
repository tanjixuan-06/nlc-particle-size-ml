# nlc-particle-size-ml

Analysis code and harmonised dataset for the manuscript:

> **Machine learning prediction of nanostructured lipid carrier particle size from pooled literature data: performance limits and the role of between-study compatibility**

The repository reproduces the tables and numerical results reported in the paper. Every script reads the single CSV in `data/`, prints its results to standard output, and writes a JSON summary next to itself.

## Why this repository exists

Machine-learning models for nanoparticle formulation are usually trained and validated on random splits of a pooled literature dataset. That protocol measures interpolation within the pool, and it does not tell you whether the model transfers to a laboratory whose data were collected under different conventions.

This code implements the other half of the analysis: leave-one-study-out extrapolation, temporal hold-out, leave-one-lipid-out extrapolation, permutation null models, the intraclass correlation of the endpoint, and the calibration and diagnostic procedures described in the paper. The headline result is negative, and reproducing it is the point — the scripts are included so that the negative finding can be checked rather than taken on trust.

## Layout

```
.
├── data/
│   └── nlc_dataset.csv        harmonised dataset (32 studies, 524 formulation–size records)
└── analysis/
    ├── common.py              shared data loading, model definition and metrics
    ├── model_comparison.py    eight model families under random CV and leave-one-study-out
    ├── temporal_validation.py hold-out by publication year (2018–2025 cut-offs)
    ├── lipid_extrapolation.py leave-one-lipid-out extrapolation (GMS, Precirol ATO 5)
    ├── composition_gate.py    composition-domain overlap gate with cluster bootstrap
    ├── calibration.py         m-point local calibration with study-level inference
    ├── permutation_test.py    within-study permutation null models
    ├── icc_analysis.py        unconditional ICC with cluster-bootstrap intervals
    ├── noise_ceiling.py       label-noise ceiling from replicate and reported SDs
    ├── conformal_prediction.py transfer of split-conformal coverage across partitions
    └── slope_heterogeneity.py between-study slope heterogeneity (DerSimonian–Laird I²)
```

## Requirements

Python 3.11 or later, with `numpy`, `pandas`, `scipy`, `scikit-learn` and `statsmodels`. No GPU is required. Random seeds are fixed, so the reported values reproduce to the stated precision.

```bash
pip install numpy pandas scipy scikit-learn statsmodels
```

## Running

```bash
cd analysis
python model_comparison.py
```

Every script runs independently. `common.py` only defines shared helpers and is not run on its own.

Most scripts finish within 15 s. Two take longer, because both fit a model inside each resample: `permutation_test.py` (about 1.5 min) and `icc_analysis.py` (about 8 min on the settings used in the paper). Both accept an environment variable to reduce the resample count while you are exploring, for example:

```bash
N_PERM=50 python permutation_test.py
N_BOOT=200 python icc_analysis.py
N_REP=200 python calibration.py
```

The defaults (`N_PERM=1000`, `N_BOOT=2000`, `N_REP=2000`) are the settings behind the numbers in the paper. A complete run of all ten scripts:

```bash
cd analysis
for f in model_comparison temporal_validation lipid_extrapolation composition_gate \
         calibration permutation_test icc_analysis noise_ceiling conformal_prediction \
         slope_heterogeneity; do
    echo "== $f"
    python "$f.py"
done
```

## Benchmark output

The first rows of `python model_comparison.py` on the released dataset:

```
n=524 studies=32
model                              CVpool   CVfold    CVmae |   LOSOmean    LOSOmed  LOSOmae  baseMAE    neg
Ridge + 2nd-degree polynomial      +0.365   +0.357     64.5 |     -329.1      -0.93    108.7     77.2  25/32
```

The leave-one-study-out mean R² is dominated by one out-of-domain fold (Curcumin + Resveratrol, R² ≈ −10 361), which is why the paper reports the median per-study R² alongside it. The median is negative as well, so the conclusion does not depend on that fold.

## Conventions

* Models are fitted on `log1p(particle_size)`; predictions are back-transformed with `expm1` and clipped to [10, 2000] nm.
* The default model is ridge regression (α = 0.5) on standardised second-degree polynomial features of the three composition variables.
* Performance is reported as study-equal-weight MAE unless stated otherwise. Random-split R² is in log space; extrapolation R² is in nm space. The two are not directly comparable.
* Uncertainty is estimated by resampling whole studies as blocks: 2000 resamples for the ICC, calibration and gate analyses, 1000 for the permutation tests.
* All hypothesis tests on the primary endpoint belong to one global Benjamini–Hochberg family, as described in the manuscript.

## Dataset

`data/nlc_dataset.csv` holds 524 formulation–size records from 32 nanostructured lipid carrier optimisation studies, harmonised to % w/w. Particle size is the Z-average in nm.

| Column | Meaning |
|---|---|
| `source` | Study label (32 studies) |
| `solid_lipid`, `liquid_lipid`, `surfactant` | Component concentrations (% w/w), harmonised across studies |
| `solid_lipid_type` | Coded solid-lipid identity |
| `lipid_name` | Solid lipid as named in the source |
| `melting_point`, `chain_length`, `hlb` | Physicochemical descriptors of the solid lipid |
| `particle_size` | Z-average particle size (nm); response variable |
| `pdi`, `size_sd`, `pdi_sd` | Polydispersity index and reported standard deviations |
| `zeta_mV`, `zeta_sd`, `ee_pct` | Zeta potential and encapsulation efficiency, where reported |
| `process_hph_pressure_bar`, `process_hph_cycles` | High-pressure homogenisation settings, where reported |
| `unit_note` | How the reported concentrations were recovered (direct % w/w, unit conversion, or reconstruction from a ratio) |
| `form_code` | Formulation identifier within a study |
| `doi`, `design` | Source DOI and experimental design, where recorded |

Study labels are short codes rather than author names. The source DOI in each row identifies the original publication.

## Notes on the data

Concentrations reported as % w/v, % v/v or mg were converted to % w/w assuming a density of about 1 g/mL, which is a reasonable approximation for the largely aqueous systems in this cohort. The manuscript reports a three-level sensitivity analysis over that assumption; the `unit_note` column records which rows required a conversion.

One included study was retracted after publication for reasons unrelated to its formulation or particle-size data. It is retained, and the manuscript reports the sensitivity analysis without it.

## Licence

Dataset: CC BY 4.0. Code: MIT.

## Citation

If you use the code or the dataset, please cite the manuscript. The reference will be added here once the article is published.

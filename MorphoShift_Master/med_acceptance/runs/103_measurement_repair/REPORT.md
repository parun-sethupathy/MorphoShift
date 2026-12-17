# Run 103: measurement-set repair (training days only)

Exploratory. Rules and configurations were declared in `AMENDMENT.md` before any number. 27,385 crops, 42 days, `GroupKFold(5)`. Intervals: day-clustered bootstrap, 2,000 draws, seed 42.

Baseline gate: reproduced 91.44 (expected 91.44).

## Configurations

| Config | Cols | CV macro-F1 | Accuracy | Δ vs base [95%] | noise03 F1 | noise03 drop | Drop change [95%] | Residual share |
|---|---|---|---|---|---|---|---|---|
| base | 23 | 91.44 | 91.96 | — | 89.82 | 1.62 | — | 7.3% |
| F1 | 31 | 91.76 | 92.31 | +0.32 [+0.11, +0.60] | 89.57 | 2.19 | +0.57 [+0.23, +0.93] | 6.7% |
| F2 | 30 | 91.71 | 92.29 | +0.27 [-0.01, +0.74] | 90.12 | 1.59 | -0.03 [-0.43, +0.72] | 6.6% |
| F3 | 31 | 92.11 | 92.69 | +0.68 [+0.40, +1.14] | 91.35 | 0.76 | -0.86 [-1.95, +0.63] | 5.6% |
| F4 | 23 | 91.5 | 91.99 | +0.06 [-0.29, +0.45] | 91.16 | 0.34 | -1.28 [-2.17, -0.40] | 7.4% |
| all | 46 | 92.43 | 92.93 | +1.00 [+0.68, +1.64] | 91.5 | 0.93 | -0.69 [-1.87, +1.08] | 5.0% |
| all_minus_F1 | 38 | 92.28 | 92.76 | +0.84 [+0.49, +1.50] | 91.38 | 0.9 | -0.72 [-2.12, +1.66] | 5.3% |
| all_minus_F2 | 39 | 92.15 | 92.61 | +0.72 [+0.27, +1.41] | 91.55 | 0.6 | -1.02 [-2.30, +0.83] | 5.1% |
| all_minus_F3 | 38 | 91.94 | 92.43 | +0.51 [+0.21, +0.99] | 91.22 | 0.72 | -0.90 [-1.62, -0.25] | 6.3% |
| all_minus_F4 | 46 | 92.47 | 93.01 | +1.03 [+0.79, +1.56] | 91.28 | 1.19 | -0.43 [-1.54, +1.17] | 4.9% |

## Per-class F1 (clean / noise03)

Skeletonema is not a Med class, so it has no F1 here.

| Config | Chaetoceros curvisetus group | Chaetoceros spp | Leptocylindrus | Chain formers (mean of 8) |
|---|---|---|---|---|
| base | 55.75 / 53.73 | 90.82 / 90.18 | 89.74 / 89.26 | 89.66 / 87.15 |
| F1 | 57.04 / 52.76 | 91.19 / 90.17 | 90.2 / 88.73 | 90.02 / 86.72 |
| F2 | 56.54 / 53.98 | 91.19 / 90.51 | 90.92 / 89.78 | 90.02 / 87.64 |
| F3 | 58.61 / 58.22 | 91.72 / 91.76 | 90.4 / 88.43 | 90.5 / 89.64 |
| F4 | 55.66 / 55.14 | 90.82 / 90.6 | 89.37 / 89.3 | 89.51 / 89.28 |
| all | 59.47 / 58.52 | 91.66 / 91.65 | 91.68 / 88.91 | 90.66 / 89.76 |
| all_minus_F1 | 58.31 / 58.62 | 91.47 / 91.78 | 91.16 / 87.97 | 90.39 / 89.53 |
| all_minus_F2 | 58.75 / 59.67 | 91.35 / 91.81 | 90.48 / 88.1 | 90.32 / 89.88 |
| all_minus_F3 | 56.48 / 55.33 | 91.13 / 90.78 | 90.86 / 89.93 | 89.93 / 89.17 |
| all_minus_F4 | 59.78 / 58.61 | 91.9 / 91.4 | 91.82 / 88.65 | 90.84 / 89.54 |

## Family selection

| Family | Clean gain | Positive folds | noise03 drop (base 1.62) | Rule a | Rule b | Passes |
|---|---|---|---|---|---|---|
| F1 | +0.32 | 5/5 | 2.19 | True | False | True |
| F2 | +0.27 | 3/5 | 1.59 | False | False | False |
| F3 | +0.68 | 4/5 | 0.76 | True | True | True |
| F4 | +0.06 | 1/5 | 0.34 | False | True | True |

## Verdict

Selected set: F1, F3, F4 (config `all_minus_F2`). Clean gain +0.72 [+0.27, +1.41] (needs >= +1.0); noise03 drop 0.6 against the baseline's 1.62 (must not be larger).

**W1 FAILED its kill rule.** The result is negative; LIB-R4 stays the model of record.

## Limits

- noise03 here perturbs the measurement library only; Swin features and the 16 estimates stay clean.
- F4 replaces the 23 columns with robust re-measurements (see AMENDMENT).

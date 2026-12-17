# Run 134: do the concept estimates carry class information beyond the measured traits? (amendment)

Written 16 December 2026, before any number of this run is computed, and committed before the script runs. This is plan item C3 in a reduced form. The author requested it on 16 December 2026, after review round 1 of AIR v0.6: the domain and devil's-advocate reviewers suspected that the estimates leak class information.

## 1. Question and boundaries

The 16 concept estimates E are regressed from the Swin-T image features. The question is whether E carries class information beyond the trait it names. In run 094, under the sparse logistic head, E beat the recorded IFCB values by 2.47 and 2.78 macro-F1 points. If E carries extra class information, the manuscript's estimation contrast is not a clean measure of estimation loss.

**Data, development only:**
- **Rows:** the 27,385 training crops on 42 days, the same rows and outer folds as run 094.
- **Sealed rows:** no sealed row, image or prediction is read.
- **Split manifest:** not opened. On 16 December 2026 the author chose not to make an exception to the sealed-data lock.
- **Recorded IFCB values:** not used, because the only loader for them (run 094 `data()`) reads the full split manifest and the feature tables.

**Reference measurements M.** Instead, the reference is the same 16 traits measured directly from pixels: `runs/121_sprint_protocol/work/measured_inputs.npz`, array `x`.
- **Coverage:** 36,983 pool rows. The training rows have role `train`, and no values are missing.
- **Order:** the column order equals the first 16 entries of the model schema (checked 16 December 2026).
- **Status of M:** M is a measurement of the named traits, not the IFCB recorded value. So the question becomes: *does E carry class information beyond direct pixel measurements of the same 16 traits?*

**Inputs (read-only):**
- `runs/094_concept_information/cache/estimates.npz`: the seed-42 split.
- `runs/094_concept_information/seed44_random/cache/estimates.npz`: the repeat split.
- `runs/094_concept_information/predictions.csv`: columns ROI, day_group and class only.
- `runs/121_sprint_protocol/work/measured_inputs.npz`.

**Folds.** The outer folds are recovered from the cache. Fitting rows of outer fold k are those where `fit{k}` is finite; the assessed rows are the rest. The script asserts that the assessed sets partition the 27,385 rows and that no day falls on both sides. The inner folds for choosing C are those of run 094: `StratifiedGroupKFold(3, shuffle=True, random_state=43)` on the fitting rows.

**Estimates.**
- Fitting rows use `fit{k}`, the inner cross-fitted estimates.
- Assessed rows use `assess`, the estimates from regressors fitted without that fold's days.

## 2. Arms (all with run 094's sparse logistic head, unchanged)

**The head:** `StandardScaler` followed by an L1 `LogisticRegression` (saga, `max_iter` 2000, `tol` 1e-3, random_state 42), with inverse class-frequency sample weights. C is chosen from {0.1, 1, 10} by mean inner-fold macro-F1; ties go to the smaller C.

| Arm | Inputs (per crop) |
|---|---|
| M | the 16 pixel measurements |
| E | the 16 estimates |
| M+D | M plus D = E − ĝ(M). ĝ is a ridge regression (alpha 1.0, after standardising M) of E on M, fitted on the fold's fitting rows with their `fit{k}` estimates and applied unchanged to the assessed rows. D is the part of each estimate that the measured traits do not explain linearly. |
| M+D̃ | M plus D permuted across crops: the fitting rows and the assessed rows are permuted separately, with numpy seed 42 for every fold and split. This is a null with the same number of columns. |

## 3. Quantities and rules (fixed here)

All quantities are pooled out-of-fold macro-F1 over the 15 classes, in points. Intervals are paired bootstraps over days: 2,000 draws with seed 42, resampling the 42 days with replacement, and percentile 95% intervals. Each quantity is reported for both splits.

**Primary: L = F(M+D) − F(M+D̃)**, the class information carried by the part of the estimate not explained by the measured traits.
- **"material leakage signal":** L ≥ 2.0 with a lower bound above 0, on both splits.
- **"detectable, not material":** lower bound above 0 on both splits, with L < 2.0 on at least one split.
- **"not detected":** otherwise.

**Secondary (descriptive):**
- F(E) − F(M): whether the estimates beat direct measurement, the analogue of run 094's −2.47 and −2.78 against recorded values.
- F(M+D̃) − F(M): the cost or gain of adding noise columns, expected to be about 0.

**Reproduction check (the run stops if it fails):** the fold structure recovered from the cache must give 3 assessed sets that cover each of the 27,385 rows exactly once, on both splits.

## 4. Interpretation limits (stated before results)

- **What D's class information could be:** if D carries class information, it may be leakage, that is image information beyond the trait. It may also be denoising, an estimate closer to the true trait than the pixel measurement. This control cannot separate the two. Either way, the estimation contrast against measured or recorded values is not a clean measure of estimation loss.
- **What ĝ can and cannot capture:** ĝ is linear, so any non-linear relation between E and M is left in D. That inflates L in the direction of "signal".
- **What M is:** M is a pixel measurement, not the IFCB recorded value used in run 094 and in Table 4.
- **No scores change:** no reported score changes. The result only decides the wording of Sections 3.5, 4.1, 4.3 and 6, and of the abstract.

## 5. Stop rules

- The run stops if any input fails the shape, order or role checks in section 1.
- The run stops if any path contains `reserved` or `097_`.

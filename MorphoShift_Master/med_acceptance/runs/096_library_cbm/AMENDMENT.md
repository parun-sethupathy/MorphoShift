# Run 096 · dated amendment: measurement-library CBM with audited residual

**Date:** 3 December 2026.

**Status:** frozen design, written **before** any development crop is scored for this candidate. Both reserves stay sealed. This amendment covers one development scoring only. Reserved evaluation needs its own §7.2 step 10 amendment later.

**Source of the candidate:** the novelty search (`research/novelty_search/FINAL_NOVELTY_REPORT.md` and `step3/RESULTS.md`, P1–P9). Every choice below was made on the 42 training days only.

## 1. Question

Does adding a directly measured shape-and-colony library and 4 audited residual terms to the run 044 concept model raise development macro-F1 enough to promote it (§7.2 step 9), while interventions keep working?

## 2. Candidate (primary candidate: `LIB-R4`)

### 2.1 Measurement estimator: unchanged run 044

- **Regressors:** `044_noise_robustness/noise_seed42.pt`, `noise_seed43.pt` and `noise_seed44.pt` (16 estimates).
- **Direct measurements:** the 7 direct pixel measurements, through `prior.forecast(old, features, direct)` exactly as in `092_full_training/refit.py`.
- **Inputs:** `092_full_training/clean_inputs.npz` (9,598 development rows: `x` 386 and `direct` 7).

Concept error is therefore identical to run 044's.

### 2.2 Library

- **Columns:** the pruned v1 set, i.e. the 33 v1 columns minus the topology, protrusion and QC groups. That leaves **23 columns**: contour (8), skeleton (6), chain (5) and symmetry (4).
- **Why pruned:** P9 tested this set on the training folds. Estimate view: 91.60 against 91.73 for the unpruned set, a difference of −0.13 (−0.58 to 0.12). Residual share 7.6%. That passed the pre-declared rule of at most 0.3 below.
- **Code:** computed by `research/novelty_search/step3/library.py`.
- **The only allowed code change:** a role option that selects development crops. The measurement functions are not edited. The code hash is recorded in `config.json`.
- **Gaps:** NaNs are filled with training-row medians.

### 2.3 Residual (k = 4, pre-declared budget ≤ 10% decision share)

**On training rows:**
- `N_train` = [run 094 out-of-fold training inputs (`inputs(d, E, k, "E", rows, "assess")`, 23 columns), the library].
- `Ridge(alpha=1).fit(N_train, x_train)`.
- `PCA(4, random_state=42)` is fitted on `x_train − Ridge(N_train)`.

**On development rows:**
- `N_dev` = [the run 044 development inputs (23), the library].
- The residual is `PCA(x_dev − Ridge(N_dev))`.

### 2.4 Class head

- **Model:** a clone of the reference EBM (run 044 settings) with `interactions=3` and inverse class-frequency weights.
- **Training rows:** fitted once on **all 27,385 training crops**.
- **Inputs:** recorded 23 + library 23 + residual 4 = 50 inputs. The head is trained on recorded values (run 095 policy).
- **At development time:** the 16 recorded inputs are replaced by the run 044 estimates.

## 3. Comparators (same 9,598 development crops)

| Name | What | Role |
|---|---|---|
| `REF044` | Frozen primary, run 044 (`092_full_training/clean_predictions.csv` `reference`, 88.19) | **Promotion baseline** |
| `H23` | Same EBM recipe as §2.4, on recorded 23 only, trained on all 27,385 | Matched control: separates the head-refit gain from the library gain |
| `LIB-R0` | §2.4 without residual terms (23 + library) | Secondary: library-only |
| `FULL092` | Run 092 full-data refit (`full_cbm`, 88.93) | Reported only |
| `IMG090`, `IMG092` | Image-only logistic models (96.16, 96.75) | Gap reporting |

## 4. Metric and statistics

- **Metric:** macro-F1 over the 15 fixed classes.
- **Intervals:** paired station-day bootstrap, 2,000 draws, seed 42 (`042_adaptive_cbm/run.py` `interval`, the same code run 092 used).
- **Also reported:**
  - accuracy;
  - per-class F1;
  - confusion matrices;
  - residual decision share (mean, and per predicted class);
  - fixes and breaks against `REF044`.

## 5. Promotion rule (all must hold; from §7.2 step 9, plus two candidate checks)

1. `LIB-R4` − `REF044` ≥ **+1.0** macro-F1, with a **positive** paired lower bound.
2. Aggregate normalized concept error is no more than 5% worse than run 044. The estimator is unchanged, so they are expected to be equal, and this is reported.
3. Fixes outnumber breaks against `REF044`.
4. **Intervention:** replacing the 16 estimates with development recorded values does not lower `LIB-R4` macro-F1 (point change ≥ 0).
5. **Residual share:** mean residual decision share is ≤ 10%.

`LIB-R4` − `H23` and `LIB-R4` − `LIB-R0` are reported with intervals but carry no gate.

## 6. One-shot rule

- Development is scored **once** for this candidate.
- Nothing in §2 changes after development results are seen.
- **If promoted:** `LIB-R4` becomes the new primary candidate, and a separate reserved-evaluation amendment follows (batch evaluator, frozen hashes).
- **If not promoted:** run 044 stays primary, and the result is reported as a negative or partial result.

## 7. Gates before any development prediction is computed

1. The split manifest SHA-256 matches `cee2fa30…700161`. No reserved ROI is in any input.
2. The `clean_inputs.npz` ROIs equal the development ROIs in `092_full_training/clean_predictions.csv`.
3. `prior.forecast(old, …)` with `044/matched_ebm.joblib` reproduces all 9,598 `reference` predictions exactly. Otherwise stop.
4. The development library NaN rate is at most the training rate + 1 point per column, and the training library is unchanged (SHA-256 recorded).
5. The training-side fits (Ridge, PCA, the three EBMs) finish before any development row is loaded into them.

## 8. Known limits (declared now)

- **Estimator mismatch.** The residual's training regression uses run 094's cross-fitted estimates, not run 044's. Run 044's regressors saw part of the training role, so their training-row estimates are in-sample. The mismatch is small, but it is a mismatch.
- **Selection on training folds.** k = 4, the pruned group set, and the decision not to use v2 were all chosen on the training-role folds (P6–P9). Development is new to this candidate, but it informed earlier project decisions (§4.1), so it is **not** a final test.
- **No stress conditions.** Noise and motion conditions are out of scope. The library would need recomputing on the stress views, which is a later step.
- **The decision share is an upper bound,** because pair terms that touch a residual feature count fully.

## 9. Budget

- Development library: about 6 minutes (9,598 crops).
- Three EBM fits on 27,385 rows: about 5 minutes.
- Bootstrap: about 1 minute.

There is no GPU training, apart from the frozen run 044 regressors in inference.

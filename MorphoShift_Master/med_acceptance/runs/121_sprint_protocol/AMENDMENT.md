# Run 121 amendment: metrics sprint protocol (v3)

Dated 9 December 2026. Written before any v3 number exists. The author approved the plan in `research/plan/2026-12-09_metrics_sprint.md`, including the order in section 5a.

## 1. Status of earlier results

- The sealed result is unchanged and stays the paper's headline: LIB-R4 87.45 macro-F1 against IMG090 94.05 and REF044 83.42 (run 097).
- The revised model (v3) will be reported in a separate, clearly labelled revision section with its own evaluation.
- No number from this protocol replaces or is pooled with a sealed, external or one-shot result.

## 2. Data rules

**Med pool.** The `train` and `development` roles of `007_day_group_baseline/split_manifest.csv` (SHA-256 `cee2fa30…0161`): 55 days, 27,385 plus 9,598 = 36,983 crops.

**Sealed days.** The 17 `reserved_test` days are never read: no image is decoded, and no feature row is loaded.
- Every loader filters by role first.
- Every loader asserts that its ROI set has no overlap with the reserved ROIs.
- The image zip is opened by member name, and reserved members are skipped before decoding.

**Outside crops: training folds only, never scored.**

| Mapped to | Source | Crops |
|---|---|---|
| Pyramimonas | SYKE 2022 `Pyramimonas_sp` | all 1,224 |
| Pyramimonas | WHOI Kaggle 2006–2013 `Pyramimonas_longicauda` | all |
| Proboscia/Rhizosolenia | WHOI Kaggle 2006–2013 `Rhizosolenia` | 2,000 sampled with seed 42 (the run 110 cap) |

- No WHOI 2014 image is used.
- SYKE Utö 2021 is not used for training. It stays available for one labelled second-use check.
- No other outside class is used: Scrippsiella, *C. curvisetus* and Hemiaulus have no outside labels.

**Fresh test.** Any fresh test set needs the author's approval to download and its own dated amendment before scoring.

## 3. Evaluation design

**Folds.**
- Outer folds: `StratifiedGroupKFold(5, shuffle=True)` grouped by `day_group` over the 55 days, built twice, with seeds 42 and 44.
- Both assignments are written to `folds.json`, and its SHA-256 is recorded before any model is fitted.

**Fitting.** Every fitted part is fitted on the training part of each outer fold only:
- library fill medians;
- Ridge and PCA for the residual;
- the EBM;
- the image head's logistic regression;
- per-class offsets;
- feature selection.

Any tuning uses inner folds grouped by day inside the training part.

**Scores.**
- Primary score: macro-F1 over the 15 classes on pooled out-of-fold predictions for the seed-42 assignment.
- The seed-44 assignment is a replication.
- Accuracy, per-class F1, ECE and residual decision share are also reported.
- Differences use a paired day-block bootstrap: 2,000 resamples, seed 42, percentile 95% interval.

**Noise check.** A noise03 drop is computed for each arm exactly as in run 105.

**Reproduction gate (before any arm).** The new harness must reproduce run 106 on run 105's folds:
- baseline LIB-R4: 91.44 macro-F1, noise03 drop 1.62;
- `combo_ns` (LIB-R4 v2): 91.52;

each within 0.05 points. If the gate fails, the run stops and nothing else is scored.

## 4. Arms, in order

Each arm is one pre-declared configuration, added to the set adopted so far.

**A0, reference.** The LIB-R4 v2 recipe (run 108) on the 55-day folds: 15 estimated inputs, measured Feret swap, 23 library columns, 4 residual components, EBM with 3 allowed interactions, monotone declared curves. Two image heads use the same folds and recipes: IMG090 and IMG092.

**A1, measured inputs.**
- All 16 schema inputs that LIB-R4 v2 estimates or swaps are computed from the crop pixels, at fit and predict time. The computation uses the same code that produced the recorded values: WHOI `ifcb-features` v1.0.0 for the IFCB features, and the project code for the symmetry cues and gray-level skew.
- **Agreement check (before scoring):** for each input, the median absolute difference from the recorded value on training crops must be ≤ 2% of the fitting IQR. Any input that fails is reported, and that input keeps its LIB-R4 v2 treatment.

**A2, outside crops.** The crops in section 2 are added to every training fold at sample weight 0.5 times their class weight, for both our model and the image heads. Two sub-arms are judged separately: A2p (Pyramimonas sources) and A2r (Rhizosolenia). Both are adopted together only if each passes on its own.

**A3, feature families.**
- Candidates: the texture and ring-wedge families of `ifcb-features` v1.0.0. HOG and random features are excluded as not interpretable.
- Families are added by forward selection on inner folds. A family enters only with an inner-fold gain ≥ +0.30, and at most 2 families are added.

**A4, EBM fitting.**
- `outer_bags=16` and up to 10 interactions, restricted to the allowed group pairs. Monotone constraints are kept. The other settings are as in the reference EBM.
- The reference EBM's settings are recorded before this arm runs.

**A5, per-class offsets.**
- Additive per-class offsets on the head scores, chosen by coordinate ascent to maximise macro-F1 on inner-fold out-of-fold scores. Grid −2.0 to +2.0 in steps of 0.1, 3 passes.
- Applied to our model and to the image heads alike.

**A6, test-time views.**
- Swin-T features are averaged over the 8 rotations and flips of each crop before they enter the residual and the image heads.
- Measured and library inputs use the original crop only.

**A7, residual of 8.** Run once, on the final configuration. Adopted only if the residual decision share stays ≤ 10%, the budget pre-declared in step 3 (`pilots.py` line 425), as well as passing the rule below.

## 5. Adoption rule (each arm against the configuration adopted so far)

An arm is adopted only if all of these hold:
1. The seed-42 macro-F1 gain is ≥ +0.30.
2. The seed-44 gain is > 0.
3. The lower bound of the 95% interval for seed 42 is > −0.25.
4. Fixes exceed breaks.
5. The noise03 drop does not rise by more than 0.50.
6. The residual decision share stays ≤ 10%.

For the image heads, the generic arms (A2, A5, A6) are judged by the same rule, so the gap is always reported against the image head's best adopted configuration.

**Final claim.** The combined v3 must beat A0 with a seed-42 95% lower bound > 0 before any improvement is claimed. Every arm is reported, adopted or not, with its numbers. Gains are not summed. A leave-one-component-out ablation of v3 is reported.

## 6. After the arms

- A separate freeze run refits v3 on all 55 days, plus any adopted outside crops, and writes `frozen.json`.
- Only after the freeze: the fresh test (own amendment), the Utö 2021 second-use check (labelled as a second use), and the run 098 stress panel.

## 7. Never

- Never read the reserved days.
- Never re-score SYKE 2022, DAPlankton FlowCam, SEA IFCB or WHOI 2014.
- Never tune on any held-out set.
- Never change the 15-class scope or the metric.
- Never select seeds after the fact.
- Never unpickle third-party pickles.
- Never edit any hash-locked file, the `frozen.json` of runs 097, 108 or 118, or any earlier run folder.

## 8. Multiplicity

There are seven arms, run in order. All results are reported without a multiplicity correction. The arm-level decisions are screening decisions; the only confirmatory claim is the final combined comparison and the fresh test.

## Addendum A, 9 December 2026 (before any arm is scored)

The stage-1 executor found that `StratifiedGroupKFold(5, shuffle=True)` gives identical fold assignments for seeds 42 and 44. Its shuffle only breaks ties, as run 094 also saw, so the seed-44 replication in section 3 would not be independent.

Change:
- **Seed-42 assignment:** unchanged; it stays primary.
- **Seed-44 assignment:** replaced by run 094's random day split (`094_concept_information/run.py`, `random_day_split`), adapted to 55 days and 5 folds:
  - days are permuted with `np.random.default_rng(44)` and dealt to 5 folds in turn;
  - the first draw is kept where every assessment fold holds all 15 classes and 12–28% of crops.

`folds.json` is rebuilt with both assignments and its SHA-256 re-recorded. No model had been fitted on either assignment when this was written. The adoption rule in section 5 is unchanged.

`folds.json` was rebuilt at 11:18 on 9 December 2026: SHA-256 `c5356a61e2301e99cd34e64b4dcd360f354eb0b747b41c2e85e45014b566a6db`.
- Seed 42 is unchanged: fold sizes 8,280, 6,186, 8,147, 7,132 and 7,238.
- Seed 44 was accepted on draw 2: fold sizes 7,121, 8,065, 6,710, 8,096 and 6,991, with all 15 classes in every fold.
- 28,407 of 36,983 ROIs change fold between the two assignments.

## Addendum B, 9 December 2026 (before any arm is scored)

**Finding.** Stage 1's agreement check (`work/agreement.json`) found that `ifcb-features` v1.0.0 reproduces only 7 of the 16 recorded inputs within 2% of the training IQR:
- **Pass:** Area, Eccentricity, Solidity, numBlobs, MinorAxisLength, Extent and estimated_biovolume.
- **Fail:** FeretDiameter, Area_over_PerimeterSquared, the three texture statistics, the three asymmetries and gray_level_skew. Their Spearman correlations with the recorded values run from 0.52 to 0.93.

The published V2/V4 tables were evidently produced by a different pipeline. Run 048 audited only 6 of the 16.

**Change.** A1 is split into two pre-declared sub-arms:

| Sub-arm | Inputs | Head |
|---|---|---|
| **A1a** (as declared in section 4) | The 7 passing inputs are measured at fit and predict time. The 9 failing inputs keep their LIB-R4 v2 treatment: fit on recorded values and estimate at prediction, with Feret on the measured swap. | Unchanged |
| **A1b** (fully measured) | All 16 inputs are the `ifcb-features` v1.0.0 values from `work/measured_inputs.npz`, at fit and predict time. No estimator is used. | Refit on these values, same recipe |

**Choice between them.** Both are judged against A0 by the section 5 rule.
- If both pass, A1b is adopted unless its seed-42 macro-F1 is more than 0.30 below A1a.
- If only one passes, that one is adopted.
- If neither passes, A1 is not adopted.

**Why A1b is preferred within the margin:**
- It removes estimation entirely.
- It gives every crop, Med or outside, the same inputs from one public code base. Outside crops have no recorded values.
- Under A1a, any outside crops added in A2 would carry estimated values for the 9 failing inputs.

**Fixed definitions.** The alternative definitions cached in `extra` (maximum and minimum Feret, raw Hausdorff asymmetries, smoothness, uniformity) are not tried as further variants. The definitions in `morphoshift/measure.py` at commit time are final.

## Addendum C, 9 December 2026 (after A1, before any A2 number)

**Status.** A1 was not adopted (stage 2, commit `c8d10c8`). A0 is the configuration that A2 is judged against. Addendum B's route for outside crops (measured inputs) is therefore closed, and this addendum fixes how outside crops get every input before A2 is scored.

**Outside crops and their sources.** All features are read from existing caches; no outside image is re-scored and no outside crop is ever assessed.

| Sub-arm | Med class label | Source | Cache |
|---|---|---|---|
| A2p | `Pyramimonas_spp` | SYKE 2022 `Pyramimonas_sp`, all 1,224 | run 119 `work/features/` |
| A2p | `Pyramimonas_spp` | WHOI 2006–2013 `Pyramimonas_longicauda`, all rows kept by run 110's cleaning (595 of 616) | run 110 `work/features_train/` |
| A2r | `Proboscia_spp._Rhizosolenia_spp` | WHOI 2006–2013 `Rhizosolenia`, the 2,000 rows run 110 sampled with `random_state=42` | run 110 `work/features_train/` |

Rows flagged `failed` are dropped, and `gated` rows are treated exactly as run 110 treated them for training. The counts actually used are reported.

**Inputs for an outside row: the assessment treatment.** An outside crop has no recorded values, so it gets the inputs an assessment crop gets.
- **15 estimated schema inputs:** predicted by the concept estimators fitted on the fold's Med fitting rows (the same estimators that predict the assessment fold). Outside rows never enter any estimator's fit.
- **FeretDiameter:** the measured swap column `qc_log_major_px` from the cached library.
- **7 direct inputs** (grid and contrast): the cached `direct` block.
- **23 library columns:** the cached `L` block, in A0's column order.
- **Residual:** the Ridge and PCA(4) are fitted on Med fitting rows only, as in A0, and then applied to the outside rows.
- **Missing values:** filled with the fold's Med fitting-row medians.
- **Head fit:** Med fitting rows keep their recorded values, as in A0. The head is fitted on Med rows and outside rows together.

**Cache checks (before scoring).** On 50 crops per source, recompute `x`, `direct` and `L` with the project functions that produced the Med caches (run 031 `live()`, run 021 `measure`, run 026 `symmetry`, step 3 `library.measure`). Each must agree with the cache to an absolute difference ≤ 1e-4 or a cosine ≥ 0.9999. The `L` column names must equal A0's 23 library columns plus `qc_log_major_px`. If any check fails, the arm stops and is reported as blocked.

**Weights.** Class weights are computed from the Med fitting rows only (run 094 `weights`). Med rows keep them unchanged, and each outside row gets 0.5 times the weight of its class.
- The image heads are refitted with `class_weight=None` and per-row sample weights built the same way, which equals `class_weight="balanced"` on Med rows.
- Before scoring, this form must reproduce the stage-2 IMG090 predictions on one fold with no outside rows. If it does not, the arm stops.
- IMG092 adds outside rows to its fitting set, with no noisy views for them.

**No rescaling.** No pixels-per-micron value is recorded for the Med, WHOI or SYKE instruments, so outside crops enter at their native pixel scale. This is a known limitation, reported with the result.

**Judgement.** A2p and A2r are each judged against A0 by the section 5 rule, on both seeds. Assessment rows, folds, the noise03 views and the bootstrap are those of stage 2.
- If only one passes, that one is adopted.
- If both pass, the combination A2pr is scored and must itself pass the rule against A0. If it fails, the sub-arm with the larger seed-42 gain is adopted.
- If neither passes, A2 is not adopted.

The image heads are judged by the same rule, except for rule 6, which does not apply to them. Their noise03 drop uses the 1,000-crop development panel. Per-class F1 for the two target classes is reported for every head, for interpretation only. Adoption follows the rule alone.

## Addendum D, 9 December 2026 (after A2, before any A3 number)

**Status.** A2 was not adopted (stage 3, commit `690eb75`). A0 remains the configuration, and A3 is judged against A0. This addendum fixes how the two families of section 4 are computed, entered and selected.

**Families.** Both are computed with WHOI `ifcb-features` v1.0.0 (run 048 vendor copy, unmodified), on the same blob image and with the same code path as `morphoshift/measure.py`.

| Family | Columns | Definition |
|---|---|---|
| Texture (6) | `ifcb_texture_{average_gray_level, average_contrast, smoothness, third_moment, uniformity, entropy}` | `texture_stats` of the blob's texture pixels. These are kept alongside the recorded schema texture inputs, which come from a different pipeline (Addendum B). |
| Ring-wedge (20) | `rw_ring_band_1..10`, `rw_wedge_band_1..8`, `rw_log_power_integral`, `rw_power_ratio` | From `ring_wedge(blobs_image)`. The 50 ring values are summed in 10 bands of 5 consecutive rings, from low to high spatial frequency. The 48 wedge values are summed in 8 bands of 6 consecutive wedges, by orientation. Then `log1p` of the power integral, and the power ratio. |

The ring-wedge bands are fixed sums, not learned. They keep each column readable as "share of spectral power in a frequency or orientation band" and cut the 100 raw values to 20.

A crop with no blob gets NaN, which is filled with the fold's Med fitting-row medians.

**Model entry.**
- The texture columns join the existing TEXTURE group. Run 105's allowed interaction pairs therefore apply to them.
- The ring-wedge columns form a new SPECTRAL group, which has no allowed interaction pair (main effects only).
- No monotone constraint is declared for any new column.
- The EBM settings and the 3 interactions are those of A0.

**Noise03.** Both families are also measured on the noise03 pixels of the 27,385 training crops, with the stage-2 noise function. They enter the noise03 view exactly as A1's measured inputs did.

**Forward selection inside each outer fold.**
- **Inner folds:** the three `StratifiedGroupKFold(3, shuffle=True, random_state=43)` splits of the outer fitting rows, the same split used for the inner cross-fitted estimates.
- **Inner assessment rows:** they take the inner cross-fitted estimates (`est_{seed}_{k}` fit-side values).
- **Inner fitting rows:** they take recorded values. Their Ridge input uses the same fit-side estimates. This is a known approximation: those estimates were fitted partly on the inner assessment rows' recorded concept values (never their labels). It affects the inner A0 baseline and every candidate alike, and touches selection only, never the outer assessment.
- **Score:** pooled inner out-of-fold macro-F1.
- **Step 1:** the family with the larger gain over the inner A0 baseline enters if that gain is ≥ +0.30.
- **Step 2:** the other family then enters if adding it gains a further ≥ +0.30.
- **Outer fold:** the head is refitted on the outer fitting rows with the selected families. If no family is selected in a fold, that fold's A3 prediction is A0's.
- **Reporting:** the selection made in every outer fold is reported.

**Judgement and futility stop.**
- A3 is judged against A0 by the section 5 rule. The image heads are not refitted, since A3 is not a generic arm.
- Seed 42 runs first. If any rule judged on seed 42 (rules 1, 3, 4, 5, 6) fails, A3 is not adopted and seed 44 is not run. Seed 44 can no longer change the decision.
- Per-class F1 is reported for every class, with *C. curvisetus* named, for interpretation only.

## Addendum E, 9 December 2026 (after A3, before any A4 number)

**Status.** A3 was not adopted (stage 4, commit `8069f93`). A0 remains the configuration, and A4 is judged against A0.

**Reference settings.** The reference EBM's settings were recorded in stage 2 (`work/ebm_reference_params.json`, interpret 0.7.8). The settings that matter here are:
- `outer_bags=1`, `inner_bags=0`;
- `learning_rate=0.015`, `max_rounds=400`, `early_stopping_rounds=20`;
- `max_bins=1024`, `max_interaction_bins=64`;
- `validation_size=0.15`, `random_state=42`.

A0 fits with `interactions=3`, restricted to run 105's allowed group pairs, and monotonises the declared curves afterwards (run 105 `monotonize`).

**A4 configuration.** A0 with two changes only:
- `outer_bags=16`;
- `interactions=10`.

The allowed-pair restriction, the monotonisation, the inputs, the residual, the weights and every other setting stay as in A0.

`n_jobs` is a compute setting, not a model setting. It may be raised to use free cores, provided that a check before scoring shows identical predictions for `n_jobs=4` and the chosen value on one small fit. If they differ, `n_jobs=4` is used.

**Judgement and futility stop.**
- A4 is judged against A0 by the section 5 rule. A4 is not a generic arm, so the image heads are not refitted.
- Seed 42 runs first. If any rule judged on seed 42 (rules 1, 3, 4, 5, 6) fails, A4 is not adopted and seed 44 is not run.
- The number of interaction terms actually selected, and the groups they pair, are reported per fold.

## Addendum F, 10 December 2026 (after A4, before any A5 number)

**Status.** A4 was not adopted (stage 5, commit `eaa608b`; gain +0.2994 against the +0.30 bar). A0 remains the configuration. A5 is judged against A0 for our model, and against IMG090 and IMG092 for the image heads.

**Scores.** The offsets are added to each head's per-class log-probabilities, `log(predict_proba)`. A per-row constant does not change the arg-max, so this is the same as adding them to the logits.

**Choosing the offsets, inside each outer fold.**
- **Inner out-of-fold scores:**
  - Our model uses the three `StratifiedGroupKFold(3, shuffle=True, random_state=43)` splits of the outer fitting rows. Inner fitting rows take recorded values, and inner assessment rows take the fit-side estimates. This is the Addendum D approximation.
  - The image heads use the same three splits, refitted on inner fitting rows.
- **Search:**
  - Coordinate ascent maximises pooled inner OOF macro-F1. All offsets start at 0. Classes are visited in sorted name order, in 3 full passes. Each class's offset is searched on the grid −2.0 to +2.0 in steps of 0.1.
  - On a tie, the value nearest 0 is kept, then the lower value.
- **Use:** the chosen offsets are applied, unchanged, to the outer assessment fold's clean and noise03 scores.

**Outer scores.**
- **Our model:** A0 is refitted per outer fold so that noise03 probabilities exist. The refit must reproduce the cached stage-2 A0 clean predictions exactly before its scores are used. If it does not, the arm stops and is reported as blocked.
- **Image heads:** refitted the same way, under the same reproduction check.

**Judgement and futility stop.**
- Each head is judged by the section 5 rule against its own reference: our model against A0, IMG090+A5 against IMG090, IMG092+A5 against IMG092. Rule 6 applies to our model only. Its residual share is A0's, because offsets do not change term contributions; it is reported anyway.
- Seed 42 runs first. Seed 44 runs only for the heads that pass every rule judged on seed 42.
- The offsets chosen in every outer fold are reported, with the per-class F1 change.

## Addendum G, 10 December 2026 (after A5, before any A6 number)

**Status.** A5 was adopted for our model and not for the image heads (stage 6, commit `5115d8d`). The configuration so far is therefore A0+A5 for our model, and IMG090 and IMG092 unchanged.
- Our model's A6 is A0+A5+A6, judged against A0+A5.
- The image heads' A6 is IMG090+A6 and IMG092+A6, judged against IMG090 and IMG092.

**Views and features.**
- **The 8 views** are the dihedral group of the grayscale crop: rotations by 0, 90, 180 and 270 degrees, each with and without a left–right flip. They are applied before padding.
- **Feature extraction:** each view goes through the frozen ImageNet Swin-T path that produced `x`:
  - run 031 `prepare` (median-of-corners fill, square pad at 1.12×, torchvision Swin-T transforms);
  - run 023 `encoder()` `features[:6]`;
  - spatial mean under fp16 autocast.
- **Averaging:**
  - The 384 embedding dimensions are averaged over the 8 views.
  - The two size dimensions, `log1p` of the original width and height, are kept from the original crop and not averaged, since they are not Swin features.
- **Scope:** the averaged vector `x8` replaces `x` for every crop, fitting and assessment alike, wherever section 4 says, which is the residual (Ridge target and PCA) and the image heads.
- **Unchanged:** the concept estimators keep the original `x`, and the cached stage-2 estimates are reused. Measured and library inputs use the original crop only.

**Reproduction check (before scoring).**
- The identity view computed by the new extractor must match the cached `x` on 200 pool crops (seed 42 sample) with a cosine ≥ 0.9999 per crop.
- If it does not, the arm stops and is reported as blocked.
- If it does, `x8` is built entirely from the new extraction, identity view included.

**Noise03.**
- **Our model:** the run 105 harness keeps `x` clean under noise03. `x8` therefore enters the noise03 view clean too, as `x` does for A0.
- **Image heads:** the 1,000-crop development panel is re-encoded from its noise03 pixels (the stage-2 noise function) over the same 8 views. The stage-2 noise check (byte-equal pixels to run 044) must pass again for these crops.

**IMG092 augmentation views.** IMG092's run 044 noisy training views are single-view cached features. Under A6 they are re-encoded over the 8 views only if run 044's augmentation can be regenerated byte-equal on 20 crops. Otherwise they are used as cached, and this is reported as a limit.

**Offsets.** A5 is part of our model's configuration. The A5 offsets are therefore re-chosen for A0+A5+A6 by the Addendum F procedure, on inner folds with `x8`.

**Judgement and futility stop.**
- Each head is judged by the section 5 rule against its reference above. Rule 6 applies to our model only.
- Seed 42 runs first. Seed 44 runs only for the heads that pass every rule judged on seed 42.

## Addendum H, 10 December 2026 (after A6, before any A7 number)

**Status.** A6 was adopted for IMG092 only (stage 7, commit `8bcfc1f`). The final configuration of our model is A0+A5, and A7 is run on it once, as section 4 says.

**A7 configuration.** A0+A5 with the residual PCA raised from 4 to 8 components. The PCA is fitted on the same Ridge residual of the original `x`; A6 was not adopted for our model.
- The 8 residual columns, `residual_0..7`, get no group from run 105 `group` (it returns `None`), so they have no allowed interaction pair, as the 4 did.
- Everything else is as in A0: inputs, estimators (the stage-2 caches are reused), library, weights, EBM settings, 3 interactions and monotonisation.
- The A5 offsets are re-chosen for A0+A5+A7 by the Addendum F procedure, on inner folds.

**Prior evidence, stated before scoring.** Step 3 pilot P6 found a residual decision share of 10.2% at k=8 (`pilots.py` line 425). That is just above the 10% budget, so rule 6 is expected to be binding. It is judged on the seed-42 mean decision share, as in stages 2 to 7.

**Judgement and futility stop.** A7 is judged against A0+A5 by the section 5 rule, with all six rules applying. It concerns our model only, so the image heads are not refitted. Seed 42 runs first, and seed 44 runs only if every rule judged on seed 42 passes.

## Addendum I, 10 December 2026 (exploratory stack; written while A7 runs, before any A7 or stack number)

**Purpose.** This measures what our model reaches when the arms with a positive clean gain are combined, including those the section 5 rule did not adopt. The result is **exploratory only**:
- It is never adopted and never enters the freeze. v3 remains the configuration the rule produced.
- Its numbers are reported as exploratory and are never claimed as v3's.

**Configurations.**

| Name | Contents |
|---|---|
| S1, full stack | A0 + A3 ring-wedge family (the family selected in all five A3 folds, used fixed with no inner selection; texture excluded) + A4 (`outer_bags=16`, `interactions=10`) + A6 (`x8` in the residual) + A5 offsets re-chosen on inner folds |
| S2, noise-robust stack | S1 without A3: A0 + A4 + A6 + A5 offsets re-chosen |

- **A7:** added to both stacks only if its seed-42 clean gain over A0+A5 is greater than 0. This is decided mechanically from `metrics_a7.json`.
- **Settings:** all other settings, inputs, estimators, groups and monotonisation are those of the component arms.

**Reporting.**
- Both seeds, for both stacks, against A0 and against A0+A5.
- The section 5 rule outcomes are reported for information: macro-F1, accuracy, balanced accuracy, 95% interval, fixes and breaks, noise03 drop, residual share and per-class F1.
- The gap to IMG092+A6.
- There is no futility stop, because nothing is adopted.

**Compute.** EBM fits use `n_jobs=4`, with at most 2 processes at once. The stack starts only after A7 has finished.

## Addendum J, 10 December 2026 (arm A8, budget-compliant stack; written after the stack results, before any A8 number)

**Arm A8.** A8 = A0 + A4 (`outer_bags=16`, `interactions=10`) + A6 (`x8` in the residual; the estimators keep `x`) + A5 offsets re-chosen on inner folds, with the residual kept at **k=4**. It is S2 of Addendum I without A7. Every other setting is that of the component arms.

**Judgement.** A8 is judged against the adopted configuration A0+A5 under all six section 5 rules. The futility stop applies: if any seed-42 rule fails, seed 44 is not run. A8 concerns our model only and has no image-head variant.

**Disclosure of post-hoc selection.** A8 is not independent of the data:
- It was defined after the single-arm results for A4 (+0.2994) and A6 (+0.2749 over A0+A5) were seen, and after the stack results of Addendum I.
- Its components were chosen on the same seed-42 folds that judge it. Its gain is therefore optimistically biased.

Three safeguards follow from this:
1. If adopted, A8 is labelled in every report as **selected after seeing results**.
2. The seed-44 rule (rule 2) is the partial check against this bias.
3. The freeze-run ablation must show A4 and A6 each contributing.

The fresh labelled test set, if one is obtained, remains the only unbiased number.

**Expectation, stated before running.** A8 sits between A0+A5 (93.12, residual share 6.16%) and S2 (94.58, 12.62%). The residual share is expected to stay under 10%, because S2's excess comes mainly from k=8.

**Compute.** EBM fits use `n_jobs=4`, with at most 2 processes at once.

## Addendum K, 11 December 2026 (arm A9, pair specialists; written before any A9 number)

**Why this arm.** All of the planned arms (A1 to A8) have run, and no fresh test data is left (run 125). The adopted configuration is A8 (v3).

Error analysis on the A8 out-of-fold predictions (seed 42) shows that most of v3's errors fall in three pairs of classes. These are also the three largest pairs at seed 44.

| Pair | v3 errors, seed 42 | v3 errors, seed 44 | IMG092+A6 errors, seed 42 |
|---|---:|---:|---:|
| `Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus` ↔ `Chaetoceros_spp` | 704 | 760 | 481 |
| `Leptocylindrus_spp` ↔ `Proboscia_spp._Rhizosolenia_spp` | 222 | 254 | 44 |
| `Centric_diatoms` ↔ `Scrippsiella_acuminata_like` | 132 | 104 | 27 |

Together these pairs hold 1,058 of v3's 1,915 seed-42 errors. *Chaetoceros curvisetus* alone costs about 1.0 of the 3.31-point gap to IMG092+A6 (per-class F1: 66.10 for v3, 80.83 for the image head).

**Arm A9 = A8 + three pair specialists.**

- **Pairs.** The three above, fixed by a rule: the three largest symmetric confusion counts of A8 at seed 42. They are fixed now and not re-chosen per fold.
- **Specialist.** For a pair (a, b), one binary glass-box model is fitted per outer fold, on the training-fold crops whose true class is a or b. Its inputs are:
  - the named inputs of A8's EBM design for those crops (estimated, measured and library inputs, as A8 builds them in that fold);
  - **4 pair residual components:** the A8 recipe (a Ridge residual of `x8` on the named inputs, then PCA) fitted on that pair's training crops only.

  The model is an EBM with `outer_bags=16`, up to 10 interactions restricted to A8's allowed group pairs, and `n_jobs=4`. Monotone declarations are applied as in A0, with the binary logit treated as class a's score.
- **Routing.** A test crop goes to the specialist for (a, b) only if A8's top two classes are exactly {a, b}. Top two here means the two highest final scores, after offsets. Every other crop keeps A8's prediction unchanged.
- **Decision.** A routed crop is predicted a if the specialist logit for a plus a bias c_ab is above 0, and b otherwise.
  - **Bias selection:** the c_ab are chosen on inner folds, like A5. The same inner splits as A8 are used, with specialists fitted on inner-training crops. The A8 inner probabilities are reused from cache.
  - **Grid and objective:** −2.0 to +2.0 in steps of 0.1, by coordinate ascent over the three pairs (3 passes). The objective is 15-class macro-F1 on the inner out-of-fold crops.
- **Residual share.**
  - For a routed crop, the crop counts as residual-decided if A8's own indicator says so, or if setting the specialist's pair-residual terms to zero flips its decision.
  - Every other crop keeps A8's indicator.
  - The pooled share must stay ≤ 10% (rule 6).
- **noise03.** The same pipeline runs on noise03 inputs: A8's noise03 top two, then the specialist on noise03 inputs. A8's outer fits are rerun to obtain noise03 probabilities, which the cache does not hold. The refit must reproduce A8's cached clean predictions exactly.

**Judgement.**
- A9 is judged against A8 under all six section 5 rules, with the futility stop: if any seed-42 rule fails, seed 44 is not run.
- Reported as well: per-class F1, the change in errors on each pair, the number of routed crops, and the gap to IMG092+A6.
- There is no image-head variant.

**Disclosure.**
- The pairs were chosen by looking at v3's cross-validation errors on the same folds that judge A9. If adopted, A9 is labelled **selected after seeing results**, like A8.
- The specialists add Swin-derived components, so this arm can raise the residual share. Rule 6 bounds it.
- No external test remains, so an adopted A9 would rest on cross-validation alone.

**Compute.** EBM fits use `n_jobs=4`, with at most 2 processes at once. All main-model inner probabilities are reused. Outer A8 refits cost about 6 minutes per fold. Binary specialist fits are expected to take about 1 minute each.

## Addendum L, 11 December 2026 (arm A10, per-day prior adaptation; written after A9, before any A10 number)

**Why this arm.** A9 failed at seed 42: −0.20 (CI −0.45 to −0.01). Its specialists gained on inner folds but lost on outer folds, mostly on the curvisetus / Chaetoceros_spp pair. The outer folds are held-out days, so the loss suggests that the class mix shifts from day to day, and fixed decision rules tuned on other days do not carry over.

A10 does not add inputs. It adapts A8's posteriors to each test day's own class mix, using that day's unlabelled crops only. This is the EM prior correction of Saerens, Latinne and Decaestecker (2002, Neural Computation 14:21–41), preceded by bias-corrected temperature scaling (BCTS; Alexandari, Kundaje and Shrikumar, ICML 2020).

**Arm A10 = A8 + per-day prior adaptation.** Per outer fold:

1. **Calibration (BCTS).** On the outer-training crops, fit one temperature T and 15 class biases b (b of the first class in sorted order fixed at 0). They minimise the unweighted negative log-likelihood of softmax(log p / T + b) on A8's cached inner out-of-fold probabilities (`a8in_<seed>_<k>_<i>`), with L-BFGS. Unweighted means the calibrated posteriors refer to the empirical class frequencies π_s of the outer-training crops, which undoes A8's balanced class weighting.
2. **Per-day EM.** For each day group, with calibrated posteriors p_i of its n crops: start π = π_s and repeat
   - q_i ∝ p_i · π / π_s, normalised per crop;
   - π ← (Σ_i q_i + α π_s) / (n + α);

   until max |Δπ| < 1e-8 or 1,000 iterations. α is a Dirichlet strength pulling π toward π_s. α = ∞ means π = π_s, which is calibration only. The adapted scores are log q_i.
3. **Offsets.** The A5 coordinate ascent (`offsets.coordinate_ascent`, unchanged grid and passes) is refitted on the adapted inner out-of-fold scores, so offsets and adaptation are not double-counted.
4. **Choosing α.** Grid {0, 25, 50, 100, 200, 400, 800, ∞}. For each α, steps 2 and 3 run on the inner out-of-fold crops, grouped by their own day groups. The α with the best inner macro-F1 after offsets is chosen; ties go to the larger α. The inner score is optimistic in the same way for every α, ∞ included.
5. **Outer prediction.** A8's cached outer probabilities (`proba` in `a8_<seed>_<k>.npz`) go through the fold's calibration, then per-day EM with the chosen α on each outer test day, then the refitted offsets, then argmax.

Labels are never used in steps 2 or 5. The unit is the day group, not the bin: the median bin holds 15 crops, and 326 of 589 bins hold fewer than 20.

**Checks before any A10 number.**
- `pred` in each A8 outer fold file equals argmax(log `proba` + `offsets`), confirming that `proba` is taken before the offsets.
- The inner probabilities rebuild exactly as `run_a8.inner_logp` assembles them.
- A unit test confirms that EM with α = ∞ returns the calibrated posteriors, and that EM on a synthetic shifted mixture recovers its prior to within 0.02.

**noise03.** The same pipeline runs on noise03 probabilities. Calibration, α and offsets come from the clean inner folds, and EM runs per day on that day's noise03 rows. For seed 42, `proba_n` is read from `a9a8_42_<k>.npz` (A9's refit, which reproduced A8 exactly). For seed 44, A8's outer folds are refitted with `noise_proba=True` and the same exact-reproduction assert as A9.

**Residual share.** A10 changes only class priors, calibration and offsets, never the EBM terms, so each crop keeps A8's residual share (rule 6 reads 7.52% at seed 42).

**Judgement.**
- A10 is judged against A8 under all six section 5 rules, with the futility stop.
- Reported for interpretation only: per-class F1; the α chosen per fold; crops changed; the gap to IMG092+A6; the calibration-only variant (α = ∞ with refitted offsets); and the L1 distance between each day's estimated π and its true class mix. Labels are used for that distance only, after prediction.

**Disclosure.**
- A10 is transductive within a day. A crop's prediction depends on the other crops from the same day group, so deployment must classify a day's crops as one batch.
- The arm was designed after seeing A9's outer-fold loss. If adopted, it is labelled **selected after seeing results**, and it rests on cross-validation alone.

**Compute.** No EBM fits for seed 42. Seed 44 needs 5 A8 outer refits for noise03 (about 6 minutes each, `n_jobs=4`, at most 2 processes).

**Addendum L, correction, 11 December 2026 (after the pre-checks, before any A10 number).** Addendum L names the wrong field. In A8's outer fold files, `proba` holds the probabilities after the offsets (softmax of log p plus offsets, as `run_a5.save_a5` saves them). `proba_base` holds the model's probabilities before the offsets. The pre-check written into Addendum L caught this:
- `pred` equals argmax(log `proba_base` + `offsets`) in all 10 folds, with 0 differences;
- A9's refit `proba` equals `proba_base` exactly.

Wherever Addendum L says `proba` for the A8 outer fold files, read `proba_base`. Nothing else changes. The inner caches `a8in_*` and A9's `a9a8_*` already hold probabilities before the offsets. The worker computed no A10 number before this note.

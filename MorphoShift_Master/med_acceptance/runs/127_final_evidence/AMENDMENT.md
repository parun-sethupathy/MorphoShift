# Run 127: final evidence for the journal paper (amendment, 11 December 2026)

This amendment was written and committed before any number in this run was computed. Run 127 changes no model. It measures four things the readiness verdict (`research/reports/2026-12-11_v3_2_literature_verdict.md`) found missing. No result here changes v3 or v3.2. Every result is reported, whatever it shows.

## Fixed inputs

- **Med pool:** the 55-day pool, 36,983 crops, 15 classes. The reserved test is spent: no `reserved_test` row and no file of run 097's reserved folder is read.
- **Folds:** the seed 42 and seed 44 assignments in run 121 `folds.json`, which `fold_sets` checks against its hash.
- **Cached out-of-fold files (run 121 `work/cache/`, read-only):**
  - `a8_<seed>_<k>.npz`: v3; `pred`, and `proba_base` (before the offsets);
  - `a10_<seed>_<k>.npz`: v3.2; `pred`, `day_names`, `day_pi`;
  - `a6_IMG092_<seed>_<k>.npz`: IMG092+A6;
  - `a5_IMG092_42_<k>.npz` (`proba_base`): IMG092;
  - `a5in_IMG092_42_<k>_<i>.npz`: IMG092 inner out-of-fold probabilities, seed 42 only.
- **v3.2:** the run 126 frozen layer (`v3_2_postproc.json`) applied to the run 122 v3 model, both loaded only after their hashes recompute.
- **Bootstrap:** the paired block bootstrap of `morphoshift.metrics.paired_bootstrap`, 2,000 draws, seed 42. The block is the day group on the Med pool and the IFCB bin on the cross-site cohorts, as in runs 123 and 125.

## E1. Daily class-mix error (ecological use)

**Unit.** The day group, 55 days. The truth `q_d` is the class proportions among day d's pool crops, over the 15 classes. Out-of-fold predictions are used, so each day is scored by a model that never saw it.

**Estimators of `q_d`:**
- **C1:** v3 classify-and-count (A8 `pred`).
- **C2:** v3.2 classify-and-count (A10 `pred`). This is the count a user of v3.2 gets.
- **C3:** v3.2's own per-day prior estimate (A10 `day_pi`, the EM estimate with the inner-fold α).
- **C3b:** unshrunk EM: the same calibrated probabilities with α = 0, run to convergence (Saerens et al. 2002).
- **C4:** IMG092+A6 classify-and-count.
- **C5:** image head with the same A10 layer. Per outer fold k, `prior_shift.fit_fold` is fitted on the IMG092 inner out-of-fold log-probabilities, exactly as A10 was fitted for A8. The fitted layer is then applied to:
  - **C5a:** the IMG092 outer probabilities, which match the inner model;
  - **C5b:** the IMG092+A6 outer probabilities, a mismatch that is declared here: the layer was fitted without the 8-view averaging.

  For both, the class mix is counted from the adapted predictions, and the EM prior is also kept. C5 is seed 42 only, because inner image-head files exist only for seed 42.
- **C6:** the training mix `pi_s` of each fold, a null baseline.

**Metrics:**
- per-day L1 distance, Σ_c |q̂_dc − q_dc|, and its mean over the 55 days;
- per class, the mean absolute error of the daily proportion;
- per class, the Pearson correlation across days between the estimated and true daily proportion, with the median over classes.

**Primary comparison.** Mean L1, C2 − C4: v3.2 counts against image-head counts, seed 42, day bootstrap. The reading "v3.2's daily class-mix error is within one percentage point of total variation of the image head's" requires the upper interval bound of C2 − C4 to be below +0.02 L1. Otherwise the difference is reported as a cost.

**Secondary comparisons:** C2 − C1, C3 − C2, C3b − C2, C2 − C5a and C2 − C5b, with the same bootstrap; seed 44 where the files exist.

**Fair-gap measurement.** The macro-F1 of C5a and C5b, against IMG092 and IMG092+A6 without the layer. The gap from v3.2 to the adapted image head is reported next to the 2.64-point gap to the unadapted one. This is a measurement, not an adoption arm: the image head is not changed by it.

## E2. Random-forest baselines

**Models**, all `sklearn.ensemble.RandomForestClassifier(n_estimators=500, max_features="sqrt", n_jobs=4, random_state=<seed>)`, with no class weights and no tuning:
- **R1:** on MedPlanktonSet `FeaturesV2.csv`, every numeric feature column, with identifiers and file-name columns dropped. The dataset paper recommends V2 for random forests. Crops are matched to feature rows by the key that runs 020 and 097 already use.
- **R2:** the same, on `FeaturesV4.csv`.
- **R3:** on our A0 input matrix, the library measurements the EBM head sees, built read-only through run 121's `arms.Inputs`. This is an opaque head on our inputs.
- **R4:** R1 under a random stratified 5-fold split (`StratifiedKFold(5, shuffle=True, random_state=42)`), ignoring days, to measure how much a random split inflates the score.

Missing feature values are filled with the training-fold median.

**Folds.** R1 to R3 use the seed 42 and seed 44 day-grouped folds. R4 uses its own folds, seed 42 only.

**Reported:** macro-F1, accuracy and balanced accuracy, pooled out-of-fold.

**Comparisons**, paired by crop with the day bootstrap:
- v3 − R1 and v3.2 − R1 at both seeds;
- v3 − R3;
- R4 − R1.

**Reading.** "Our model beats a random forest on the dataset's features" requires both seeds' lower bounds above 0 for v3.2 − R1. Otherwise it is reported as no difference shown, or as a loss. R4 − R1 is reported only as the inflation from a random split. A random-split score is never compared with a day-grouped one as like for like.

## E3. v3.2 across sites (test reused)

**Cohorts:**
- Utö 2021 as defined in run 123, the cohort's fourth use;
- the SYKE 2025 fresh cohort as defined in run 125 (1,083 crops, 3 scored classes), its second use.

Both are labelled "test reused" wherever they appear.

**Models:**
- v3.2 as frozen in run 126;
- the recorded v3 predictions of runs 123 and 125, which are not recomputed.

**Day unit for the per-day adaptation:** the sampling date in each bin id, for each instrument separately.

**Diagnostic:** v3.2 without offsets (calibration and EM, then argmax), only because runs 124 and 125 found that the Med offsets' effect depends on the site.

**Scoring and intervals:** exactly as in runs 123 and 125: mapped classes, the run 099 bin-paired bootstrap, and the per-class sign rule for verdicts.

**Comparisons:** v3.2 − v3 on each cohort, and v3.2 − IMG092 on the SYKE 2025 cohort. No decision about v3 or v3.2 follows from E3. It is reported as a secondary analysis.

## E4. Forward-in-time split (pool reused)

**Split.** The 55 day groups are ordered by date (`YYYYMMDD` in the day name), with ties broken by station name. The first 33 days are the training block and the last 22 the test block. If a test-block day shares a date with a training-block day at the other station, that whole date moves to the test block. The report gives the cut date, the station mix and the class counts on each side.

**Label.** "Pool reused". Every design choice of v3 and v3.2 was made by cross-validation over these 55 days, so this is not a held-out test. It measures how the models extrapolate forward in time, which is closer to how they would be deployed.

**Models refit on the training block only**, through the same code paths as the cross-validation folds:
- **v3:** A0+A4+A6+A5, through the A8 path. Its concept estimators are refitted on the training block, and its inner splits come from `families.inner_splits`.
- **v3.2:** the A10 layer, fitted by `prior_shift.fit_fold` on v3's inner out-of-fold log-probabilities, and applied per test day.
- **IMG092+A6** and IMG092, through the run 121 A6 and A5 code paths.
- **IMG092 with the A10 layer**, if its inner out-of-fold probabilities are produced on the way. Otherwise it is skipped, and the skip is stated.
- **R1** (random forest on FeaturesV2).

**Scoring.** Macro-F1 over the classes with at least 10 test-block crops, with the excluded classes listed. Accuracy is also reported, and so are the E1 class-mix metrics on the test days.

**Comparisons:** v3.2 − v3, v3.2 − IMG092+A6, and v3.2 − R1, with the day bootstrap over the 22 test days.

**Fallback.** If the full v3 path cannot be refitted within the time cap, the report says which components were refitted and which were dropped. A partial model is never labelled v3.

## Integrity

- Each stage writes its numbers to `metrics.json` and its predictions to `work/`.
- The desktop recomputes each headline number independently before it enters the ledger or the paper.
- No locked file of runs 000 to 126 is edited.

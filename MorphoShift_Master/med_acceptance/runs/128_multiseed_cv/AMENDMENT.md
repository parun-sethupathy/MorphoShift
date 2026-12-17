# Run 128: split-seed variation of v3, v3.2, the image head and the forest (amendment, 12 December 2026)

This amendment was written and committed before any number in this run was computed. Run 128 changes no model and adopts nothing. It measures how much the day-grouped cross-validation scores and gaps move when the assignment of days to folds changes. The paper's Limitations state that "seed and refit variation is unmeasured"; this run measures the split part of it. Every result is reported, whatever it shows.

## Fixed inputs

- **Med pool:** the 55-day pool, 36,983 crops, 15 classes, loaded through run 121 `run.py inputs()` (read-only). The reserved test is spent: no `reserved_test` row and no file of run 097's reserved folder is read.
- **Run 121 and run 127 files are read only.** Run 121's helpers that write caches (`get_estimates`, `inner_logp`, `save_a5`) are not called; every new file goes under `128_multiseed_cv/work/`. Run 127 `run_e4.py` is the template: the same calls, repeated per outer fold.

## New split seeds

Seeds **43, 45 and 46**, each through run 094's `random_day_split` rule (run 121 Addendum A, `morphoshift.folds.random_day_folds`): five folds, every fold holding all 15 classes and 12 to 28% of the crops, days dealt in turn after a permutation by `default_rng(seed)`. This is the rule of the existing seed 44. The three assignments are checked to differ from each other and from seeds 42 and 44. If a seed's assignment equals an earlier one, the next unused integer above 46 replaces it and the replacement is logged.

## Models, per outer fold (all refitted on the fold's training days)

- **v3:** A0+A4+A6+A5 through the A8 path (`run_a8.fit`, `KD` 4, `outer_bags` 16, `interactions` 10): concept estimates on the training days with inner cross-fitting, three inner EBM fits for the inner out-of-fold probabilities, the A5 offsets chosen on them by `offsets.coordinate_ascent`, and the outer EBM fit. noise03 views are not scored in this run.
- **v3.2:** the A10 layer (`prior_shift.fit_fold` on v3's inner out-of-fold log-probabilities, then `predict_batch` per test day).
- **IMG092+A6:** `arms.run_image_fold("IMG092", D8, a, b)`.
- **IMG092+A6 + A10 layer:** the layer fitted on IMG092's inner out-of-fold probabilities and applied to the IMG092+A6 outer probabilities (run 127 C5b, the same declared mismatch).
- **R1:** random forest on FeaturesV2 (run 127 E2 settings: 500 trees, `max_features="sqrt"`, no class weights, `random_state` equal to the split seed, training-fold medians for missing values).

The EBM, estimator, PCA and logistic-regression fitting seeds stay as in runs 121 and 127. This run varies the split only; fitting-seed variation stays unmeasured and is reported as such.

## Reported

Per seed, on pooled out-of-fold predictions of all 36,983 crops: macro-F1, accuracy and balanced accuracy per model; v3's residual decision share; per-class F1.

Per seed, paired day-block bootstrap (`metrics.paired_bootstrap`, 2,000 draws, seed 42):
1. v3.2 − IMG092+A6
2. v3 − IMG092+A6
3. v3.2 − (IMG092+A6 + A10 layer), the like-for-like gap
4. v3.2 − v3
5. v3 − R1 and v3.2 − R1

**Across seeds (primary summary).** For each model's macro-F1 and each of the six gaps: mean, standard deviation, minimum and maximum over all split seeds available: 42 and 44 from runs 121 and 127 (read from their out-of-fold files) and 43, 45, 46 from this run. Seed 42 used `StratifiedGroupKFold` and the others the random day split; the summary is also given over the four random-split seeds alone. The like-for-like gap exists for seed 42 (run 127 C5b) and the new seeds only.

**Reading rules, fixed now:**
- A gap's sign is called stable if it has the same sign at every seed.
- The between-seed standard deviation of v3.2's macro-F1 is compared with the half-width of the seed-42 bootstrap interval of v3.2 − v3 (0.87). If it is larger, the paper states that split choice moves scores more than the reported intervals suggest.
- No result here changes v3, v3.2, the adoption decisions of run 121, or the sealed-test headline.

## Stop rules and limits

- At most two EBM fitting processes at once, `n_jobs` 4 (16 GB RAM).
- The run proceeds seed by seed, 43 first. If the run must stop before all three seeds finish, the completed seeds are reported and the missing ones are named.
- A seed with a failed fit is rerun from its cache; no fold is dropped from a seed's pooled score.
- Label: pool reused, measurement only. Every design choice was made on these 55 days.

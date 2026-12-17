# Run 124: decomposing the Utö 2021 cross-site regression (post-hoc diagnostic; amendment, 11 December 2026, about 06:05 IST)

Written after run 123's result and before any model below is fitted or scored. Authority: the author's request for unattended overnight work (10 December 2026).

## Status

This is a **post-hoc diagnostic** and the **third use** of SYKE Utö 2021. It:
- adopts nothing;
- changes no frozen model;
- is labelled post hoc wherever it is reported.

Utö cannot confirm any choice that this run suggests. A revision motivated by this run (for example dropping the offsets) needs its own pre-registered amendment and evaluation on data that has not been used, not on Utö.

## Question

Run 123 found v3 − LIB-R4 v2 = −2.99 and IMG092+A6 − IMG092 = −5.31 on Utö. Two changes are confounded there:
- refitting on 55 days instead of 42;
- the sprint components A4, A6 and A5.

This run attributes the regression step by step.

## Models

Every model is fitted once on all 36,983 pool crops with the run 122 code path and settings. The run 122 full-data cross-fitted estimates and final estimator are reused, with no new estimator fit. The models are scored on the run 123 Utö features without any refit on Utö.

| Step | Model | Change from the previous step |
|---|---|---|
| L0 | LIB-R4 v2 (run 108, 42 days) | as scored in run 123 |
| L1 | A0 on 55 days (`outer_bags=1`, 3 interactions, residual on `x`) | the refit |
| L2 | A0+A4 on 55 days (`outer_bags=16`, 10 interactions, residual on `x`) | A4 |
| L3 | A0+A4+A6, which is v3 without offsets (run 123 column) | A6 |
| L4 | v3 (run 123 column) | A5 |
| L1o | A0+A5 on 55 days: L1 plus offsets chosen as in run 122, by coordinate ascent on the run 121 seed-42 out-of-fold `proba_base` of A0 (`a5_A0_42_*`) | A5 without A4 or A6 |
| I0 | IMG092 (run 092, 42 days) | as scored in run 123 |
| I1 | IMG092 refitted on 55 days with single-view `x` and the same augmentation views as run 122 | the refit |
| I2 | IMG092+A6 (run 123 column) | A6 |

## Reporting

For each step: macro-F1 over the 4 mapped classes, accuracy, per-class F1, and the share of predictions outside the 4 classes. Each step difference (L1−L0, L2−L1, L3−L2, L4−L3, L1o−L1, I1−I0, I2−I1) is reported with the run 099 bin-paired 95% interval (2,000 draws, seed 42). There is no decision rule, because nothing is adopted.

## Checks

1. **Reproduction.** Run 122 code fitted for L1 and L2 must reproduce, as one fold on seed-42 fold 0, the run 121 A0 and A4 cached predictions exactly. A failure stops the run.
2. **Hashes.** The run 122 and run 123 hashes recompute before use.
3. **Isolation.** No earlier run file is edited, and SYKE 2022 and all spent data remain untouched.

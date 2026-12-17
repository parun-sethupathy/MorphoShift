# Run 107: pairwise neural additive model (NA2M) tuning under nested cross-validation (amendment, 6 December 2026, about 05:35 IST)

Written before any number of this run was computed. Run 106 was still running at the time of writing; no compute of this
run starts before `runs/106_glass_box_combo_nosmooth/REPORT.md` exists. Specification: `research/nam_tuning_brief.md`.
Everything here is exploratory.

## Question
Can a tuned NA2M head reach the head-switch threshold (+1.0 CV macro-F1 over EBM-3) on the LIB-R4 inputs?

## Data and folds
Identical to run 104: the 27,385 run 094 training crops, `GroupKFold(5)` over the 42 training days (run 103 `Data().F`),
LIB-R4 columns (run 103 `D.matrix((), tag)`), per-fold library median fill, Ridge(alpha=1) + PCA(4) residual, fit on
recorded values, assess on run 094 out-of-fold estimates. The noise03 assessment matrix is built as in run 105
`stage_nam`: noise03 library cache filled with the clean fitting-row median, estimates unchanged, residual recomputed.
No reserved, sealed, DAPlankton or SYKE 2022 data is read and no development crop is fitted or scored. Note: the
inherited run 094 loader (`025_full_direct/scale.py load_inputs`, used by runs 094 to 106) opens a feature cache that
holds training and development rows and then keeps the 27,385 training rows only.

Reference: EBM-3 = 91.44, noise03 drop 1.62, per-crop predictions from run 105 `work/fold_base_<k>.npz`.
Run 104 NA2M = 91.85.

## Gate
Config 0 (run 104's network, optimiser and fit procedure, seed 42), run through this run's generalised trainer on the
five outer folds, must give pooled CV macro-F1 91.85 +/- 0.05. The fold matrices are asserted equal to run 104
`fold_matrices`. If the gate fails the run stops.

## Search space
Config 0 = run 104 exactly: width 32, 2 hidden layers, dropout 0, term dropout 0, weight decay 1e-4, lr 3e-3, output
penalty 0, batch 512, label smoothing 0, 10 pairs, jitter 0, at most 60 epochs with a 60-epoch cosine schedule.

Configs 1 to 24: random search, `numpy.random.default_rng(42)`, each dimension drawn uniformly and independently in this
order: width {32, 64, 128}; hidden layers per term {2, 3}; dropout {0, 0.1, 0.2}; term dropout {0, 0.05, 0.1}; weight
decay {1e-4, 1e-3, 1e-2}; learning rate {1e-3, 3e-3}; output penalty {0, 1e-4, 1e-3}; batch {512, 1024}; label smoothing
{0, 0.05}; pairs {10, 20}; jitter sd {0, 0.1, 0.2}. A draw equal to an earlier one is redrawn. The list is written to
`work/configs.json` before the first fit. Configs 1 to 24 use at most 100 epochs with a 100-epoch cosine schedule.

Definitions: dropout is inverted dropout after each hidden ReLU. Term dropout zeroes a whole term output, independently
per crop and term, with inverted scaling. Output penalty = lambda times the mean squared term output (over crops, terms
and classes, before term dropout), added to the weighted cross-entropy. Jitter = Gaussian noise of the stated sd added
during training to the standardised measurement-library columns only (the 23 LIB-R4 columns, not the 23 estimate/direct
inputs, not the residual). Predictions use no dropout and no jitter.

Epochs, as in run 104: 15% of the fitting days (`GroupShuffleSplit`, seed 42) held out, best held-out macro-F1 epoch,
then a refit on all fitting rows for that many epochs.

## Interaction pairs
10 pairs: each outer fold's EBM-10 pairs from `runs/104_head_comparison/work/fold_<k>.npz`. 20 pairs: an EBM with
`interactions=20` (same estimator and weights as run 104) fitted on each outer fold's fitting rows, pairs saved in
`work/`. Inner folds reuse the outer fold's pairs, so pair choice (not net fitting) has seen the inner assessment days.
This leak affects selection only, never the outer held-out fold.

## Nested selection
For each outer fold k: `GroupKFold(3)` over that fold's fitting days. Each inner fit rebuilds the library fill, Ridge and
PCA on its own inner fitting rows. Every config is scored by mean inner clean macro-F1 over the 3 inner folds (seed 42).
Ties go to the lower config index. noise03 is not used for selection.

## Outer evaluation
- **nam_nested** (headline): the best config of outer fold k, trained on all outer fitting rows as a 5-seed ensemble
  (seeds 42 to 46, each running the whole epoch-selection-and-refit procedure; logits averaged, so each term is the mean
  of five term nets and the model stays additive), assessed on the held-out fold, clean and noise03. Predictions pooled.
- **nam104_ens5** (control): config 0 as the same 5-seed ensemble. Separates ensembling from tuning.
- **nam_best_nonnested** (optimistic, only if time allows): every active config, seed 42, on the five outer folds; the
  one with the best pooled clean macro-F1 is then run as a 5-seed ensemble. It selects on the folds it reports, so it can
  never be the basis of a switch.

## Rule
A switch is supported only if `nam_nested` gains >= +1.0 CV macro-F1 over EBM-3 (91.44) **and** its noise03 drop is no
larger than EBM-3's (1.62). The gain is reported with a day-clustered bootstrap interval (2,000 draws, seed 42,
`097_reserved_test/evaluate.py paired`). Even if the rule passes there is no freeze and no refit on all 42 days in this
run: the user decides, and any confirmation must wait for fresh held-out data, never the spent reserve.

## Reported
CV macro-F1, accuracy, change vs EBM-3 with interval and per-fold changes, noise03 macro-F1 and drop with the
change-in-drop interval (run 103 `drop_interval`), per-class F1, number of terms, mean residual share of each decision
(as run 105 measures it for NAMs, on the ensemble's averaged term contributions), chosen config per outer fold, inner
and outer scores. Also, descriptively, nam_nested against nam104_ens5 (paired interval).

## Budget
Cap 8 h wall in total. If the projected inner search exceeds 5 h after the first outer fold, only config 0 and draws 1
to 12 are used, for all folds, and the report says so. Skip order if short of time: nam_best_nonnested (run only if its
projected end is within 7 h of the session start, 05:25 IST), then the 20-pair option (configs asking for 20 pairs would
be dropped from all folds). One job at a time, no installs.

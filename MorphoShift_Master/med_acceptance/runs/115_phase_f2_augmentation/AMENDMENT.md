# Run 115: Phase F step 2, F2 augmentation (pre-registration amendment, 6 December 2026)

Written before any augmented view of a training crop is computed for fitting and before any gate or F2 number. It copies sections 1 to 3 and 5 of run 114 `PROTOCOL_F.md` and the settled open items. If this text and `PROTOCOL_F.md` differ, this text governs. The gate numbers are recorded after this amendment and do not change it.

## Decisions settled by the desktop session (6 December 2026)
1. Noise criterion: **both** the harness noise03 drop (no larger than 1.46) and the full-pipeline noise03 drop (no larger than the baseline's full-pipeline drop measured in the gate).
2. F1 is not part of this run. Phase C sets are not accepted as confirmations; nothing is scored on them.
3. Readability thresholds accepted: at most 53 terms (every fold), 0 non-monotonic declared curves, mean residual share at most 0.0655.
4. Motion blur is held out of training. Checkpoints: F2 scored by 15 December 2026, freeze 27 December 2026.
5. Library passes: 4-process pool as run 103, resumable per chunk of 1,000 crops.
6. **Image-only twin and baseline recipe: run 092**, `StandardScaler` + `LogisticRegression(C=1, class_weight="balanced", max_iter=1000, random_state=42)` on the 386-dimensional features (run 092 `refit.py`). The runs 105 and 106 harness contains no image-only recipe, so there is nothing to reconcile there. The frozen run 092 comparator was fitted on clean crops plus noisy views; the **baseline** here is the same recipe on clean rows only, the **twin** the same recipe on the three F2 rows per crop. The difference between them is only the training rows.

## Harness (PROTOCOL_F section 1)
- Data: the 27,385 run 094 training crops on the 42 training days. Development days, the Med reserved test, SYKE 2022 and DAPlankton are never opened.
- CV: `GroupKFold(5)` over days as runs 105, 106 and 108 (`r105.Data().F`). Day-clustered paired bootstrap (2,000 draws, seed 114) for every interval, implemented on per-day confusion matrices.
- Estimator cross-fitting: run 094 outer folds, `StratifiedGroupKFold(3, shuffle, seed 42)`. Every estimate of a crop (clean or any view) comes from estimators that never saw the crop's day. Head, Ridge and PCA are fitted inside each of the 5 CV folds; the head trains on recorded values (run 095 policy). The shared mild leak (Ridge and PCA fitted on estimates whose estimators saw the held-out days) is identical in baseline and F2.
- **Gate (before any F2 number):** the unchanged LIB-R4 v2 harness (run 108 recipe, fitted per fold through this run's matrix code) must reproduce clean macro-F1 91.52 plus or minus 0.02 and harness noise03 drop 1.46; the code's matrices for the baseline case must be array-identical to run 105 `matrices`. The baseline image-only head (run 092 recipe, clean rows) is scored on the same folds. Baseline full-pipeline noise03 drops for LIB-R4 v2 and the image-only head are measured and logged. If 91.52 does not reproduce, the run stops and F2 is not scored. The time of one estimator refit is measured and logged first.

## Evaluation views (never used for training)
clean; **noise03 harness** (library on the noise03 image from the run 103 cache, Swin features and estimates clean); **noise03 full** (run 044 noise03, SD 0.03: library, Swin features and estimates all on the noisy image); **defocus** (Gaussian blur radius 1, run 098/049 `view`); **motion** (5 pixel linear blur, run 098/049 `view`). The image-only models are scored on clean, noise03 full, defocus and motion.

## F2 configuration (one for the glass-box model, one for the twin; no search)
- Each training crop gets exactly two augmented views of its grayscale crop, before the Swin encoder and the library:
  1. noise view: Gaussian noise, SD uniform in [0.01, 0.05], generator seeded by SHA-256 of `ROI:phaseF:noise` (first 8 bytes, little endian; SD drawn first, then the noise from the same generator, as run 044);
  2. blur view: Gaussian blur (PIL), radius uniform in [0.5, 1.5], seed from `ROI:phaseF:blur`.
  Each crop contributes three rows (clean, noise, blur). Justification: run 098 gap to IMG090 widened under noise03 (-2.91 clean, -4.30 noise03); the plan names blur as a weak spot; run 044 noise-trained estimators; ranges bracket the evaluation settings (0.03; 0.7 and 1.0). Motion is untrained.
- Estimators: 16 Swin estimators (`fit_projection`, mode wide, seeds 42, 43, 44, 40 epochs, run 094 settings) refit inside each of the 3 run 094 outer folds on the clean, noise and blur rows of the fitting days (clean recorded targets for all three rows); they predict all views of the held-out days.
- Per CV fold: Ridge(alpha=1) and PCA(4, random_state=42) on the stacked rows (run 105 `matrices` logic, library fill medians and the `qc_log_major_px` swap median over the stacked rows), then the run 108 head recipe (EBM settings of the reference, 3 interactions, inverse class-frequency weights computed over crops and given to each of a crop's three rows, G4 allowed pairs, G1 monotonisation, run 105 `monotonize`). The inputs are LIB-R4 v2's. No hyperparameter is searched. Training rows carry the library columns (and the swapped measured column) of their own view with recorded values elsewhere; assessment rows carry estimates and the library of the evaluation view.
- Twin: run 092 recipe on the 386-dimensional features of the same three rows per crop and the same 5 folds.
- Number of configurations tried: glass-box 1, twin 1, baseline v2 1, baseline image-only 1.

## Metrics and adoption (PROTOCOL_F section 5)
Reported for the F2 model, LIB-R4 v2, the F2 twin and the baseline image-only head: macro-F1, accuracy, balanced accuracy, ECE (15 bins), Bray-Curtis (class histograms), the drop under each evaluation view, per-class F1, and for glass-box models the terms, declared non-monotonic curves and mean residual share. The F2 model is a replacement candidate only if all hold against LIB-R4 v2's baseline CV:
1. clean macro-F1 within 0.5 point of 91.52 or above (difference to LIB-R4 v2 at least -0.5), paired day interval reported;
2. harness noise03 drop at most 1.46 and full-pipeline noise03 drop at most the baseline's full-pipeline drop from the gate;
3. at most 53 terms in every fold, 0 non-monotonic declared curves, mean residual share at most 0.0655.
Switch threshold: gain at least +1.0 macro-F1 with the lower interval bound above 0. Fairness readout (not a criterion): the F2 gain of the glass-box model minus the gain of its twin, day-clustered, on each view. If the rule fails the result is "no F2 model"; nothing is retried.

## Outputs
`run.py`, `run_log.txt`, `gate.json`, `metrics.json`, `REPORT.md`, `work/` (view features and library values, estimates, fold models, predictions).

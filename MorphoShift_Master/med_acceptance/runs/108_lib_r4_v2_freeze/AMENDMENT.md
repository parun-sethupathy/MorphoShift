# Run 108: freeze of LIB-R4 v2 (freeze amendment, 6 December 2026, about 12:00 IST)

Written before the final model is fitted. The user approved the freeze on 6 December 2026 ("Yes, freeze it") after
reading run 106's report.

## What is frozen
**LIB-R4 v2** = the run 106 configuration `combo_ns`, refitted once on all 27,385 run 094 training crops (42 days):
- **Inputs:** LIB-R4's 23 recorded/estimated inputs with **FeretDiameter replaced by `qc_log_major_px`** (G8; r = 0.94
  on training crops, run 105 `work/g8_corr.json`). `qc_log_major_px` is a v1 library column computed by the hash-locked
  `research/novelty_search/step3/library.py`, so no new measurement code is needed. That leaves 15 Swin-estimated
  inputs, 7 direct inputs, 1 direct replacement, the 23 LIB-R4 library columns, and 4 residual PCs (50 inputs).
- **Residual:** Ridge(alpha=1) on [run 094 out-of-fold estimates with the swap, library] -> Swin features, then
  PCA(4, random_state=42) on the training residual, exactly as runs 096 and 105.
- **Gaps:** library NaNs and `qc_log_major_px` NaNs filled with all-training-row medians (stored in the bundle).
- **Head:** clone of the reference EBM (`pilots.ebm` settings), 3 interactions, inverse class-frequency weights,
  trained on recorded values (run 095 policy), with **G4**: interactions limited to run 105's allowed group pairs
  (SIZE x SHAPE, SIZE x CHAIN, SIZE x TEXTURE, SHAPE x CHAIN, CHAIN x TEXTURE).
- **G1:** after fitting, the 10 declared (measurement, class, direction) shape functions are made monotone by weighted
  isotonic regression over their ordinary bins (run 105 `monotonize`, unchanged).

The code path is run 105 `run.py` (`layout`, `matrices` logic, `fit_fold` logic, `monotonize`), imported read-only.
The full-data matrices are built by the same function as the CV folds, with fitting rows = all 27,385 crops.

## Evidence it rests on (training days only, post hoc)
Run 106 CV: 91.52 macro-F1 (+0.09 [-0.24, +0.46] vs LIB-R4's 91.44), noise03 drop 1.46 vs 1.62, 0 non-monotonic
declared curves, 15 estimated inputs. The configuration was chosen after seeing run 105 on the same folds, so the
evidence carries selection optimism. LIB-R4 v2 matches LIB-R4 on accuracy and noise robustness within error; the case
for it is readability.

## Checks in this run
1. The run 105 gate harness still reproduces 91.44 (run 106 gate, same day): not re-run here.
2. Full-data fitting matrix built two ways (run 105 `matrices` with one all-rows fold, and this run's explicit copy that
   keeps the Ridge, PCA and fill medians) must be identical.
3. The fitted head must have 53 terms, every pair in the allowed groups, 0 non-monotonic declared curves, and pass run
   105 `check_binning`.
4. In-sample training macro-F1 is logged as a sanity check only. It is not a performance number.

## What this run does not do
- No development, reserved, sealed, DAPlankton or SYKE 2022 crop is read or scored. The Med reserve is spent and is
  never used again.
- LIB-R4 (run 096) stays frozen and unchanged; all its reported numbers stand. LIB-R4 v2 has **no held-out number yet**.
  Its first held-out evaluation needs its own dated amendment and fresh data (fresh Med days or SYKE 2022, per the
  roadmap).
- No earlier run folder or hash-locked file is edited.

## Outputs
`run.py`, `models.joblib` (ridge, pca, head, names, swap, fill medians), `frozen.json` (SHA-256 of this amendment,
`run.py`, `models.joblib` and every code file the fit imports), `run_log.txt`, `REPORT.md`.

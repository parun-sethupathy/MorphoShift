# Run 106: glass-box combination without smoothing (G1 + G4 + G8), amendment, 6 December 2026, 05:24 IST

Written before any number of this run was computed. Follows run 105 (`runs/105_glass_box_ablation/`), whose combined
model (G1 + G3 s3 + G4 + G8) was not adopted because its noise03 drop (2.48) was worse than the baseline's (1.62).
The user approved this follow-up test on 6 December 2026 ("Yes, test it").

## Status: post hoc, exploratory
This configuration was chosen **after** seeing run 105's per-item results on the same five cross-validation folds.
Run 105 showed that G3 smoothing (s3) alone raised the noise03 drop to 2.19, while G1 (1.60), G4 (1.59) and G8 (1.45)
did not. Dropping G3 is therefore a selection made with knowledge of the outcome, and any pass here carries selection
optimism. The report must say so. Nothing here is confirmed on held-out data.

## Model, data, harness (unchanged from run 105)
- Current model: **LIB-R4** (run 096). Development only on the **27,385 run 094 training crops (42 days)**,
  `GroupKFold(5)` over days. No development, reserved, external or SYKE crop is read. No hash-locked file or earlier
  run folder is edited.
- Code: run 105 `run.py` is imported read-only (`-B`); its working-folder globals are redirected to this run's `work/`.
  Run 105's G8 inputs (`equiv_clean.npz`, `equiv_noise03.npz`, `g8_corr.json`) are copied unchanged into this run's
  `work/` so no file in run 105 is written.
- noise03 perturbs the measurement library and the swapped-in measurement only; Swin features, estimates and the 7 direct
  inputs stay clean (same as runs 103 and 105).
- **Gate:** a fresh refit of the baseline in this folder must give CV macro-F1 **91.44 +/- 0.02** and noise03 drop
  **1.62 +/- 0.02**; otherwise the run stops.

## The one configuration tested
`combo_ns` = baseline EBM settings (no G3 smoothing parameters) with:
- **G1:** the same 10 declared (measurement, class, direction) pairs as run 105, isotonic post-processing per class.
- **G4:** interactions restricted to run 105's declared allowed group pairs (SIZE x SHAPE, SIZE x CHAIN,
  SIZE x TEXTURE, SHAPE x CHAIN, CHAIN x TEXTURE), 3 interactions.
- **G8:** run 105's swap table (estimated FeretDiameter replaced by `qc_log_major_px`, r >= 0.9), giving 15 estimated
  inputs.

No other configuration is run. No setting is tuned.

## Reported
Same as run 105: CV macro-F1, accuracy, change from baseline with a day-clustered bootstrap interval (2,000 draws,
seed 42), noise03 macro-F1 and drop, change in drop with interval, mean residual share, number of terms, median number of
terms explaining 90% of a decision, roughness (native and grid), declared non-monotonic curves, per-class F1.

## Decision rule (copied from `research/glass_box_ablation_ideas.md`, same as run 105)
Adopt only if all three hold, against this run's reproduced baseline:
1. CV macro-F1 within 0.5 of the baseline (>= baseline - 0.5);
2. noise03 drop no worse than the baseline's (<= baseline drop);
3. readability better: fewer terms, smoother curves (both roughness scores <= 0.7 x baseline), fewer non-monotonic
   declared curves, or fewer estimated inputs.

## If the rule passes
Because the choice is post hoc, a pass here is recorded as **"passes the rule, provisional"**. No freeze and no refit on
all 42 days happen in this run. A freeze (dated freeze amendment, refit on all 42 training days, `frozen.json`, in a new
run folder) needs the user's decision after reading this run's report. No development data is scored in this run.

## If the rule fails
LIB-R4 stays the model of record, and the report states which condition failed.

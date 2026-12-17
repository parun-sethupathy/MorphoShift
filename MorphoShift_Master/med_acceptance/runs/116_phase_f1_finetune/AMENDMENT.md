# Run 116: Phase F step 3, F1 last-stage fine-tuning (pre-registration amendment, 7 December 2026)

Written before the first backbone fit and before any F1 number. It copies run 114 `PROTOCOL_F.md` section 4 with the items settled in `research/phase_f_step3_brief.md`, scored and judged under sections 1, 2 and 5 with the decisions of run 115 (`research/phase_f_step2_brief.md`, run 115 `AMENDMENT.md`). The user approved starting F1 on 7 December 2026 after reviewing run 115.

## Baselines (quoted from run 115's gate, re-checked before any F1 number)
LIB-R4 v2: clean macro-F1 91.52, harness noise03 drop 1.46, full-pipeline noise03 drop 5.98. Image-only head (run 092 recipe, clean rows): 95.88 clean, full-pipeline noise03 drop 7.18. Before any F1 number, run 115's saved baseline predictions are reloaded and must reproduce 91.52 and 95.88. F2 and its twin (run 115) are reported alongside as a descriptive comparison only; nothing is selected between F1 and F2 in this run.

## F1 configuration (one per model; no search)
- Encoder: the frozen Swin-T stage 1 to 3 encoder of the project (`features[:6]`, ImageNet weights, mean pooled to 384 plus the 2 log image dimensions = 386 features, as run 008 and runs 044 and 115).
- Trainable: `features[4:6]` (stage 2 to 3 patch merge and the six stage-3 blocks). Stages 1 and 2 (`features[0:4]`) frozen and kept in eval mode.
- Training: 3 epochs, batch 8, AdamW with weight decay 0.05, learning rate 1e-5 for the blocks and 1e-3 for the new head, cosine decay over all steps with no warm-up or restart, fp16 autocast with gradient scaling, torchvision default stochastic depth in the trainable stage, seed 42 (weights, shuffling), **clean crops only**. No combined F1 + F2 model.
- **Glass-box backbone:** objective MSE on the 16 recorded concepts standardised by the fitting rows' median and interquartile range (the run 094 projection scaling), through a new run 094 wide MLP head (386 -> 256 -> 128 -> 16, GELU). No class label enters the estimator path.
- **Twin backbone:** objective class cross-entropy (unweighted) through a new linear 384 -> 15 head on the pooled features.
- **Folds:** two backbones per run 094 outer fold (`StratifiedGroupKFold(3, shuffle, seed 42)` over days), each fitted on that fold's fitting days only: 6 fits. Every crop's features (all views) come from the backbone of the outer fold that held its day out.
- **Recomputed:** Swin features of all 27,385 crops for the views clean, full-pipeline noise03, defocus and motion with the fold backbones (glass and twin separately). The library is backbone independent, so run 115's library caches and the run 103 caches are reused for every view. Then the 16 estimators per outer fold (run 094 settings, wide MLP, seeds 42 to 44, 40 epochs, clean rows of the fitting days) on the glass-box backbone's features; then the 5-fold Ridge, PCA(4) and run 108 head on clean rows (run 115 code path, `TV = clean`); and the run 092 logistic head (C = 1, balanced) on the twin backbone's clean features in the same 5 folds.
- Backbones are saved only in `work/backbones/`. No run 044 regressor, run 008 feature file or hash-locked file is touched.

## Sanity step (stability check, not selection)
After the first fit (glass-box backbone, outer fold 0): the mean training loss of epoch 3 must be lower than that of epoch 1, and the held-out concept MSE (standardised, 16 concepts, outer fold 0 held-out days) of the fine-tuned network must not exceed 1.10 times the MSE of the frozen backbone's run 094 estimators on the same crops. Both are logged. If either fails, the run stops and is reported; the configuration is not changed.

## Evaluation, metrics and adoption (unchanged from run 115)
Views: clean, harness noise03 (library only; Swin features and estimates clean), full-pipeline noise03, defocus r = 1, motion 5 px. Day-grouped `GroupKFold(5)` CV on the 42 training days; paired day-clustered bootstrap (2,000 draws, seed 114). Metrics: macro-F1, accuracy, balanced accuracy, ECE (15 bins), Bray-Curtis, drops per view, per-class F1; terms, declared non-monotonic curves and mean residual share for glass-box models; training loss per epoch per backbone. The F1 model is a replacement candidate only if all hold against LIB-R4 v2's baseline: (1) clean macro-F1 difference at least -0.5; (2) harness noise03 drop at most 1.46 and full-pipeline noise03 drop at most 5.98; (3) at most 53 terms in every fold, 0 non-monotonic declared curves, mean residual share at most 0.0655. Switch threshold: +1.0 with the lower bound above 0. Fairness readout: F1 gain of the glass-box model minus the gain of its twin, per view, day-clustered. If the rule fails, the result is "no F1 model". Configurations tried: F1 glass-box 1, F1 twin 1.

## Scope
The 42 training days only. Development days, the Med reserved test, SYKE 2022 and DAPlankton are not opened. No edit to frozen files or earlier runs.

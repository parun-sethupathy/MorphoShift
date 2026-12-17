# PROTOCOL_F: Phase F (optimisation) protocol, DRAFT, not pre-registered

Draft of 6 December 2026 (run 114). Nothing here has been fitted or scored. It becomes binding only when the user approves it and a dated `AMENDMENT.md` of the step 2 run copies it. Parameters are justified from earlier runs, never from a number produced in run 114 (this run produced only audit counts and timings).

## 0. Fixed frame (decisions of 6 December 2026)

- Ordering (b) of run 113 `PHASE_F_PLAN.md` section 5. Development uses the 42 training days only (27,385 crops). **Development window ends 27 December 2026.** At the end, whatever exists is frozen, including the case "no F model". Phase D is run afterwards as one SYKE 2022 pass (section 7).
- Options: F2 augmentation first. F1 fine-tuning of the last Swin-T stages second, only if time allows. F3 synthetic images excluded. No generated image is ever used.
- No fresh Med days exist (`FRESH_DAYS.md`: four unused days, 162 crops, none in the 15 modelled classes), so SYKE 2022 is the only clean held-out set for an F model. The Med reserve is spent and is never used. DAPlankton follows its own protocol and the same freeze rule.
- The Phase C sets are **not** accepted as secondary confirmations (open item 3). Nothing is scored on them.

## 1. Harness and baselines (shared by every option)

- Day-grouped CV: `GroupKFold(5)` over the 42 days, as runs 105, 106 and 108. Day clustering for all intervals (paired day bootstrap, 2,000 draws, seed 114, run 103 `ev.paired` and `drop_interval`).
- Estimator cross-fitting is that of run 094: `StratifiedGroupKFold(3, shuffle, seed 42)` outer folds over days. Every crop's estimate (clean or any view) comes from estimators that never saw the crop's day. The run 105 head trains on recorded values (run 095 policy), so no inner cross-fitting is needed. One shared leak, identical in baseline and F models and therefore not a bias in paired differences: the Ridge and PCA of a 105 fold are fitted on estimates whose estimators saw the 105 held-out days.
- **Step 2 starts with a gate:** the unchanged LIB-R4 v2 harness reproduces 91.52 macro-F1 (plus or minus 0.02) and noise03 drop 1.46, and the baseline image-only head is evaluated on the same folds. Only then is any F configuration scored. The baseline twin number and the full-pipeline baseline drops (section 4) are computed in that gate and logged before any F fold.

## 2. Evaluation views (never used for training)

All computed once for all 27,385 crops and shared by every model:

| View | Recipe | Library | Swin and estimates |
|---|---|---|---|
| clean | none | run 103 cache | run 008 features |
| noise03, harness | run 044 `noise03`, SD 0.03 | run 103 noise03 cache | **clean** (as in runs 105 and 106) |
| noise03, full | same image | same cache | encoded and estimated on the noisy image |
| defocus | Gaussian blur radius 1.0 (run 098) | new pass | new encode |
| motion | 5 pixel linear blur (run 098) | new pass | new encode |

The harness noise03 view keeps runs 105 and 106 comparable (91.52, drop 1.46). The full-pipeline views are the realistic ones, and the only ones on which the image-only twin can show a noise drop.

## 3. F2: augmentation, one declared configuration

**Views.** Each training crop gets exactly two augmented views, built on the grayscale crop before the Swin encoder and the library:
1. noise view: Gaussian noise with SD drawn uniformly from 0.01 to 0.05, seed from SHA-256 of `ROI:phaseF:noise` (run 044 `training_noise` recipe);
2. blur view: Gaussian blur with radius drawn uniformly from 0.5 to 1.5, seed from `ROI:phaseF:blur`.

Each crop therefore contributes three rows (clean, noise, blur). Justification from earlier runs: in the run 098 stress panel the gap between LIB-R4 and the image-only head (IMG090) was -2.91 points clean and widened to -4.30 under noise03, while defocus (-1.67) and motion (-1.49) did not widen it; `PHASE_F_PLAN.md` also names blur as a known weak spot of the glass-box model, and run 044 noise-trained estimators added 0.031 macro-F1 under noise (interval spanning zero). Noise and blur are therefore the two families declared. The two ranges bracket the evaluation settings (0.03; 0.7 and 1.0) without equalling them. One view per family gives each family equal weight, and the cost is bounded by one library pass per view (`PILOT.md`). **Motion blur is deliberately not trained**, so it measures transfer to an unseen degradation. Rotation and brightness are not included: no run reviewed for this draft names them as a weak spot (the review was not exhaustive), and each would add a library pass.

**Twin.** The image-only head of run 090 (balanced logistic regression, C = 1.0, fixed; recipe to be read from run 090, not tuned) on the 386-dimensional features of the same three rows per crop, the same 5 folds, the same weights. Number of configurations: **1 for the glass-box model, 1 for the twin.**

## 4. F1: last-stage fine-tuning, one declared configuration, only if time allows

Started only if F2's CV has been scored and at least 5 days of the window remain (target: F2 scored by 15 December, F1 started by 18 December). Otherwise F1 is not run.

- **Trainable:** `features[4:6]` (stage 2 to 3 patch merge and the six stage-3 blocks, 10.96 M parameters); stages 1 and 2 frozen. Same stage cut as the frozen estimator features (run 031 `features[:6]`), so the estimator interface stays 384 + 2 features.
- **Training:** 3 epochs, batch 8, AdamW, weight decay 0.05, learning rate 1e-5 for the blocks and 1e-3 for the new linear head, cosine decay with no warm restart, fp16 autocast, stochastic depth as in the torchvision default, seed 42, **clean crops only** (so F1 isolates fine-tuning; a combined F1 + F2 model is not declared). The learning rate and epochs are conventions for fine-tuning a pretrained backbone and a compute bound (`PILOT.md`: about 20 min per fit), not tuned. Backbone fine-tuning has no earlier run in this project (run 083 was frozen only).
- **Two backbones per run 094 outer fold** (each fitted on the fitting days of that fold only): (i) glass-box backbone, objective the MSE on the 16 standardised recorded concepts through the 094 wide MLP head; (ii) twin backbone, objective class cross-entropy through a linear 384-to-15 head. The twin's training gets exactly the same epochs, batch, learning rate, folds and views.
- **Recomputed:** Swin features of every crop for the clean and four evaluation views from the fold's fitted backbone (out-of-fold, so a crop's features never come from a backbone that saw its day); the 16 estimators and the 5-fold Ridge, PCA and head as in F2 (clean rows only); the twin's logistic head on the twin backbone's features.
- Number of configurations: **1 glass-box, 1 twin.**

## 5. Metrics and adoption (all on the 42-day CV, day-clustered)

Reported for the F model, LIB-R4 v2, the image-only twin, and the baseline (unaugmented, unfine-tuned) image-only head: macro-F1, accuracy, balanced accuracy, ECE (15 bins), Bray-Curtis on class histograms, the drop under each evaluation view, per-class F1, terms, declared non-monotonic curves and the mean residual share for the glass-box models. The number of configurations tried per model is listed.

**Adopt an F model as a replacement candidate for SYKE** only if all hold against LIB-R4 v2's baseline CV (run 106 rule, unchanged):
1. clean macro-F1 within 0.5 point of 91.52 or above, with the paired day interval reported;
2. noise03 drop (harness) no larger than 1.46 **and** full-pipeline noise03 drop no larger than the baseline's full-pipeline drop measured in the step 2 gate;
3. readability no worse: at most 53 terms, 0 non-monotonic declared curves, mean residual share no larger than 0.0655 (thresholds proposed here; open item 4).

**Switch threshold:** a gain of at least +1.0 macro-F1 with the lower interval bound above 0 on the 42 days is what would justify calling the F model better rather than equivalent (as in W1 and W4).

**Fairness readout, not an adoption criterion:** the F gain of the glass-box model minus the gain of its twin on the same views (day-clustered difference of differences), together with the F-model-to-twin gap against the baseline gap. A model can improve and still lose ground to a better-tuned twin; the report states which.

Run 107 caution applies: inner-fold gains shrank from +0.97 to +0.22 on outer folds, so no search is run; if the declared configuration fails the rule, the result is "no F model".

## 6. Freeze

27 December 2026 at the latest. At freeze, for each of LIB-R4 v2, LIB-R4, the image-only head, the F2 model and twin, and the F1 model and twin (if they exist): a frozen file with SHA-256, a dated freeze amendment, and the statement of which configurations were tried (one per option and model). The refit for freezing uses all 42 days with the cross-fitting structure above. A model that is incomplete on 27 December is not scored. Nothing is edited after the freeze; run 108's frozen files stay untouched.

## 7. Final one-shot SYKE 2022 pass

After the freeze, **one** pass over SYKE 2022 under run 113 `PROTOCOL_D_SYKE2022.md` (its class mapping, metrics and noise-gated smoothing report apply). All predictions of all frozen models are written to disk before any metric is read. Models, in this order: LIB-R4 v2, LIB-R4, the untuned image-only head, the F2 model, the F2 twin, the F1 model, the F1 twin (the last four only if frozen). No model is changed after the metrics are read. Primary metric is the macro-F1 of that protocol, and the reporting follows the plan's section 4 item 4. The DAPlankton FlowCam reserve follows by its own protocol under the same freeze rule.

## 8. Open items for the user

1. **Noise criterion.** The draft requires both the harness noise03 drop and the full-pipeline noise03 drop to be no worse. Is the full-pipeline condition wanted (it is the one F2 can actually move; it needs a baseline measurement in the step 2 gate)?
2. **F1 objective for the glass-box backbone.** Draft: concept regression on the 16 recorded targets, so no class label enters the estimator path, against a class-trained twin. Alternative: both use class cross-entropy and share one backbone (cheaper, but class information then reaches the estimators and the glass-box meaning weakens). Which?
3. **Phase C sets as secondary confirmations** (roadmap amendment): still open; nothing is scored on them.
4. **Readability thresholds** in section 5 item 3 (53 terms, 0 non-monotonic curves, residual share 0.0655).
5. **Motion blur held out of training** and **F1 on clean crops only**: confirm, or declare a combined F1 + F2 configuration (costs one more run and a second configuration per model).
6. **Time box checkpoints** (F2 scored by 15 December, F1 started by 18 December): confirm or move.
7. **Library cost uncertainty.** One extra library pass is 45 min to 2 h (`PILOT.md`); four passes are needed. If the slow figure holds, the F2 library passes alone take about 8 h, still inside the window.
8. **Twin recipe.** The run 090 image-only head is taken as the twin; its exact code path is read at step 2 start and any deviation is written into the step 2 amendment.

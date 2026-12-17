# Run 122: v3 and the image head frozen

v3 is **A0 + A4 + A6 + A5** (**selected after seeing results**) and the image head is **IMG092+A6**. Both are fitted on all 36,983 pool crops (55 days). **There is no held-out number for either model.** Every score below is cross-validation on the pool the configurations were chosen on, or an in-sample sanity figure. A first held-out number needs fresh labelled data and its own dated amendment.

## What v3 is, and why

- LIB-R4 v2 inputs (run 108).
- EBM with `outer_bags=16` and `interactions=10` (A4).
- Residual Ridge and PCA(4) fitted on `x8`, the 8-view averaged Swin features (A6); the concept estimators keep `x`.
- Per-class offsets on the log-probabilities (A5).

The amendment reads v3 mechanically from run 121 `metrics_a8.json`, which records arm A8 as **adopted** (passes all rules judged): seed-42 gain over A0+A5 +0.68 points (95% interval +0.36 to +1.25), seed-44 gain +0.51 (+0.10 to +0.85). A8 was assembled after the single-arm results on the same folds were seen, so it carries the label **selected after seeing results** and its CV scores are optimistic.

## Cross-validation (55 days, pooled out-of-fold)

| Seed | Model | Macro-F1 | Accuracy | Balanced accuracy |
|---|---|---|---|---|
| 42 | v3 | 93.80 | 94.82 | 93.88 |
| 42 | IMG092+A6 | 97.11 | 97.57 | 97.82 |
| 44 | v3 | 93.86 | 94.78 | 94.05 |
| 44 | IMG092+A6 | 97.22 | 97.68 | 97.87 |

Image head minus v3, with paired day-block bootstrap 95% intervals:

| Seed | Macro-F1 | Accuracy | Balanced accuracy |
|---|---|---|---|
| 42 | +3.31 (+2.78 to +4.35) | +2.75 (+2.07 to +3.45) | +3.94 (+3.23 to +4.97) |
| 44 | +3.36 (+2.77 to +4.43) | +2.90 (+2.15 to +3.78) | +3.82 (+3.02 to +4.87) |

v3's residual decision share is 7.52% at seed 42 and 7.41% at seed 44 (budget 10%).

## Ablation (leave one component out, seed 42, for information)

v3 at seed 42: 93.80 | 94.82 | 93.88 (macro-F1, accuracy, balanced accuracy). A contribution is v3 minus the model without the component, so a positive number favours keeping it.

| Component | Model without it | Macro-F1 / accuracy / balanced accuracy without it |
|---|---|---|
| A5 | A0+A4+A6 | 93.12 / 93.34 / 95.05 |
| A4 | A0+A6+A5 | 93.39 / 94.47 / 93.60 |
| A6 | A0+A4+A5 | 93.72 / 94.66 / 93.95 |

| Component | Macro-F1 contribution | Accuracy contribution | Balanced accuracy contribution | Fixes / breaks |
|---|---|---|---|---|
| A5 | +0.67 (+0.11 to +1.66) | +1.48 (+0.72 to +2.36) | -1.17 (-1.54 to -0.52) | 997 / 450 |
| A4 | +0.40 (+0.09 to +0.86) | +0.35 (+0.11 to +0.68) | +0.28 (-0.06 to +0.58) | 339 / 208 |
| A6 | +0.08 (-0.30 to +0.58) | +0.16 (-0.19 to +0.56) | -0.08 (-0.31 to +0.32) | 412 / 353 |

- **A5:** interval positive for macro-F1, accuracy; negative for balanced accuracy.
- **A4:** interval positive for macro-F1, accuracy; includes 0 for balanced accuracy.
- **A6:** interval includes 0 for macro-F1, accuracy, balanced accuracy.

v3 is not changed on the basis of this table (amendment). Balanced accuracy is the mean recall over the classes present. The without-A5 and without-A4 models come from run 121 caches; the without-A6 model (A0+A4+A5) was fitted here, and its outer fits differ from the run 121 A4 caches in 0 predictions.

## Checks

1. **Reproduction: passed.** The freeze code run as one fold (seed-42 fold 0, 8,280 crops) differs from the run 121 predictions in 0 clean, 0 pre-offset and 0 noise03 predictions (largest probability difference 0.0e+00). Predicting through the stored-bundle code path gives 0 differences; the image head gives 0.
2. **Model shape: passed.** 60 terms with 10 pairs, all in the run 105 allowed groups; 0 of 10 declared curves non-monotone; `check_binning` passed.
3. **In-sample sanity (not a performance number):** v3 macro-F1 96.27 with cross-fitted estimates and 96.48 with the final estimator; image head 98.99.
4. **Hashes: passed.** `frozen.json` holds SHA-256 of 46 files (amendment, `run.py`, model files, imported code) and 21 input files; all recompute.

## Offsets of the frozen model

Chosen on the seed-42 out-of-fold pre-offset log-probabilities (macro-F1 93.12 to 94.29, the second figure being in-sample for the offsets).

| Class | Offset |
|---|---|
| Asterionellopsis_cf._glacialis | -1.2 |
| Centric_diatoms | +1.3 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | -1.4 |
| Chaetoceros_spp | +0.1 |
| Cryptophyceae | -1.2 |
| Haslea_silbo | +0.9 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | -1.4 |
| Leptocylindrus_spp | +0.0 |
| Proboscia_spp._Rhizosolenia_spp | -0.1 |
| Prorocentrum_redfieldii | -1.4 |
| Pyramimonas_spp | +0.0 |
| Scrippsiella_acuminata_like | -0.9 |
| Tenuicylindrus_belgicus | -1.1 |
| Thalassionema_spp | -0.7 |
| Thalassiosira_gravida | -0.8 |

## Files

`v3_bundle.joblib` (EBM, Ridge, PCA, offsets, input layout and fill medians), `v3_estimator_seed{42,43,44}.pt`, `image_head.joblib`, `frozen.json`, `metrics.json`. `run.py` holds the prediction path (`head_matrix`, `predict_v3`, `load_estimator`). Model files are not tracked by git.

## Limits

- No held-out number. No reserved, sealed, DAPlankton, SYKE 2022, SEA or WHOI 2014 crop was scored.
- Selected after seeing results: see above.
- The offsets come from out-of-fold scores of models fitted on about 80% of the pool and are applied to a model fitted on all of it.
- LIB-R4 (run 096) and LIB-R4 v2 (run 108) stay frozen and their numbers stand.

## Desktop verification (2026-12-11, about 05:40 IST)

**Recomputation.** I recomputed the following independently from the run 121 fold caches and this run's ablation files:
- v3 93.80;
- without A5, 93.12;
- without A4, 93.39;
- without A6, 93.72. For this one I re-chose the offsets by coordinate ascent from the `abl_in_*` inner probabilities and applied them to `abl_out_*`.

All four match `metrics.json`.

**Run history.** The laptop slept during the ablation, at about 03:10. That killed the executor and both workers after outer folds 0 and 1. I removed the stale claim files for folds 2–4 and restarted two `run.py ablate` workers, which finished at 05:26. I then ran `run.py report`. The freeze itself (`frozen.json`, 02:03) was complete before the sleep and was not re-run. Every outer ablation fit matches the run 121 A4 cache with 0 differences.

**Reading against Addendum J.** Addendum J asked the ablation to show that A4 and A6 each contribute:
- A4 does: macro-F1 +0.40 (CI +0.09 to +0.86).
- **A6 does not:** macro-F1 +0.08 (CI −0.30 to +0.58).

Most of A8's gain over A0+A5 comes from A4 once A6 is present. As the amendment requires, v3 is not changed after the fact. A6 is recorded as a component with no demonstrated contribution inside v3. A future revision could drop it, which would also simplify the model, but only under a new pre-declared amendment.

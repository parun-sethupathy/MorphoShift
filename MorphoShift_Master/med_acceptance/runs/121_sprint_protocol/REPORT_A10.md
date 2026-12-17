# Run 121 stage 16: arm A10 (per-day prior adaptation over A8)

**Decision:** A10 against A8: **adopted** (passes all rules judged). Our model's configuration is A10 (**selected after seeing results**).

A10 = A8 + bias-corrected temperature scaling (BCTS) fitted on A8's inner out-of-fold probabilities + EM prior correction run separately on each test day's unlabelled crops + A5 offsets refitted on the adapted inner scores. The Dirichlet strength alpha is chosen per fold on the inner folds (`inf` = calibration only).

**Transductive:** a crop's prediction depends on the other crops of the same day group, so deployment must classify a day's crops as one batch.

**Post-hoc design (Addendum L):** the arm was designed after seeing A9's outer-fold loss. If adopted, it is labelled **selected after seeing results**, and it rests on cross-validation alone.

Scores are on pooled out-of-fold predictions of the 55-day pool (36,983 crops), 15 classes. Intervals are paired day-block bootstrap 95% intervals (2,000 resamples, seed 42).

## Rule outcomes (section 5, against A8)

| Rule | Outcome |
|---|---|
| 1_seed42_gain_ge_0.30 | pass |
| 2_seed44_gain_gt_0 | pass |
| 3_seed42_lower_bound_gt_-0.25 | pass |
| 4_fixes_gt_breaks_seed42 | pass |
| 5_noise03_drop_rise_le_0.50 | pass |
| 6_residual_share_le_10pct | pass |

- Seed-42 gain: +0.6703 (95% interval -0.2116 to 1.5283).
- Seed-44 gain: +0.2606 (-0.4480 to 1.0703).
- Fixes and breaks (seed 42): 761 and 562.
- noise03 drop rise (seed 42): -0.3230 (limit +0.50).
- Residual decision share (seed 42): 7.52% (budget 10.00%); every crop keeps A8's value, since no EBM term changes.

## Scores

| Configuration | Seed | Macro-F1 | Accuracy | Balanced accuracy | ECE |
|---|---|---|---|---|---|
| A8 | 42 | 93.7956 | 94.8219 | 93.8774 | 0.0044 |
| A10 | 42 | 94.4660 | 95.3600 | 94.4892 | 0.0070 |
| A10_cal | 42 | 93.9172 | 94.8895 | 94.0323 | 0.0059 |
| A8 | 44 | 93.8558 | 94.7787 | 94.0506 | 0.0050 |
| A10 | 44 | 94.1164 | 95.0139 | 94.3499 | 0.0090 |
| A10_cal | 44 | 93.7297 | 94.6516 | 93.9201 | 0.0068 |

ECE is that of the probabilities after the offsets.

## Gains and crops changed

| Comparison | Seed | Gain (95% interval) | Crops changed | Fixes | Breaks |
|---|---|---|---|---|---|
| A10 vs A8 | 42 | +0.6703 (-0.2116 to 1.5283) | 1,400 | 761 | 562 |
| Calibration only vs A8 | 42 | +0.1216 (-0.1334 to 0.4237) | 393 | 194 | 169 |
| A10 vs A8 | 44 | +0.2606 (-0.4480 to 1.0703) | 1,468 | 725 | 638 |
| Calibration only vs A8 | 44 | -0.1260 (-0.3287 to 0.1092) | 313 | 117 | 164 |

A10 minus the calibration-only variant (the share of the change due to the per-day adaptation): seed 42 +0.5488 (-0.3468 to 1.3701); seed 44 +0.3866 (-0.3229 to 1.2172).

## Per-class F1

| Class | A8 (42) | A10 (42) | Change (42) | Calibration only (42) | A8 (44) | A10 (44) | Change (44) | Calibration only (44) |
|---|---|---|---|---|---|---|---|---|
| Asterionellopsis_cf._glacialis | 98.7524 | 98.7672 | +0.0148 | 98.8613 | 98.8132 | 98.8132 | +0.0000 | 98.7029 |
| Centric_diatoms | 93.3174 | 94.7646 | +1.4472 | 93.8767 | 93.7967 | 94.4637 | +0.6670 | 93.9357 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | 66.1017 | 63.8372 | -2.2645 | 66.1179 | 65.1243 | 62.0290 | -3.0953 | 63.9731 |
| Chaetoceros_spp | 94.5638 | 94.6089 | +0.0451 | 94.6238 | 94.3682 | 94.2878 | -0.0805 | 94.1567 |
| Cryptophyceae | 97.6155 | 97.3620 | -0.2535 | 97.7238 | 97.6111 | 96.8480 | -0.7632 | 96.9863 |
| Haslea_silbo | 99.6904 | 99.7466 | +0.0561 | 99.6904 | 99.6335 | 99.8311 | +0.1976 | 99.7467 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | 97.2690 | 97.6607 | +0.3917 | 97.0261 | 97.3194 | 97.6956 | +0.3762 | 97.0662 |
| Leptocylindrus_spp | 93.3723 | 95.7771 | +2.4048 | 93.2734 | 93.2068 | 95.1370 | +1.9301 | 93.4742 |
| Proboscia_spp._Rhizosolenia_spp | 91.5888 | 94.6718 | +3.0830 | 91.4769 | 90.8716 | 93.5597 | +2.6881 | 90.9788 |
| Prorocentrum_redfieldii | 99.2532 | 99.6592 | +0.4059 | 99.1842 | 99.2840 | 99.4893 | +0.2053 | 99.2502 |
| Pyramimonas_spp | 90.7119 | 91.9796 | +1.2677 | 91.2429 | 91.7014 | 90.6264 | -1.0750 | 91.2249 |
| Scrippsiella_acuminata_like | 93.7398 | 96.4011 | +2.6613 | 94.2076 | 94.8437 | 97.3193 | +2.4756 | 95.1060 |
| Tenuicylindrus_belgicus | 96.3676 | 98.6499 | +2.2823 | 96.6075 | 97.4488 | 99.1184 | +1.6696 | 97.4811 |
| Thalassionema_spp | 98.5115 | 98.8480 | +0.3365 | 98.4463 | 98.9354 | 99.0041 | +0.0686 | 98.9812 |
| Thalassiosira_gravida | 96.0790 | 94.2557 | -1.8233 | 96.3989 | 94.8780 | 93.5230 | -1.3550 | 94.8820 |

Per-class F1 is for interpretation only; adoption follows the rule.

## Calibration and alpha per fold, seed 42

Inner macro-F1 after offsets for each alpha:

| Fold | T | NLL before | NLL after | Chosen alpha | alpha 0.0 | alpha 25.0 | alpha 50.0 | alpha 100.0 | alpha 200.0 | alpha 400.0 | alpha 800.0 | alpha inf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1.0019 | 0.2045 | 0.1582 | 50.0 | 93.8459 | 93.9068 | 93.9192 | 93.8924 | 93.8575 | 93.8979 | 93.7380 | 92.8479 |
| 1 | 0.9984 | 0.1816 | 0.1487 | 200.0 | 94.7507 | 94.7776 | 94.7932 | 94.8035 | 94.8335 | 94.8093 | 94.7227 | 93.7673 |
| 2 | 1.0173 | 0.1810 | 0.1410 | 200.0 | 94.9447 | 95.0368 | 95.0145 | 95.0762 | 95.1104 | 95.0777 | 95.1080 | 94.5389 |
| 3 | 0.9906 | 0.2009 | 0.1560 | 25.0 | 94.7342 | 94.8069 | 94.7733 | 94.7563 | 94.7573 | 94.6985 | 94.5717 | 93.6644 |
| 4 | 1.0019 | 0.1748 | 0.1372 | 400.0 | 94.6706 | 94.6954 | 94.7192 | 94.7332 | 94.7822 | 94.8083 | 94.7987 | 94.3330 |

## Calibration and alpha per fold, seed 44

Inner macro-F1 after offsets for each alpha:

| Fold | T | NLL before | NLL after | Chosen alpha | alpha 0.0 | alpha 25.0 | alpha 50.0 | alpha 100.0 | alpha 200.0 | alpha 400.0 | alpha 800.0 | alpha inf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.9943 | 0.1911 | 0.1540 | 200.0 | 94.5489 | 94.6306 | 94.6591 | 94.6309 | 94.6670 | 94.6223 | 94.5567 | 93.5646 |
| 1 | 1.0343 | 0.1825 | 0.1567 | 25.0 | 94.7530 | 94.8113 | 94.7882 | 94.7556 | 94.7316 | 94.7300 | 94.6464 | 93.6029 |
| 2 | 1.0122 | 0.2005 | 0.1568 | 100.0 | 94.7824 | 94.7899 | 94.8327 | 94.8662 | 94.8434 | 94.8115 | 94.8120 | 93.9120 |
| 3 | 1.0109 | 0.1747 | 0.1397 | 200.0 | 94.3415 | 94.3380 | 94.3850 | 94.3969 | 94.4326 | 94.3927 | 94.3536 | 93.6126 |
| 4 | 1.0032 | 0.2066 | 0.1549 | 200.0 | 94.1267 | 94.2083 | 94.2138 | 94.2405 | 94.2687 | 94.2495 | 94.2674 | 93.4777 |

## noise03 drop

| Seed | A8 | A10 | Rise | Calibration only |
|---|---|---|---|---|
| 42 | 1.5740 | 1.2510 | -0.3230 | 1.6622 |
| 44 | 1.9002 | 1.4330 | -0.4672 | 1.9338 |

The drop is clean minus noise03 macro-F1 on the 27,385 training crops with a noise03 view. Calibration, alpha and offsets come from the clean inner folds; EM runs per day on that day's noise03 rows.

## Estimated day priors

L1 distance from each day's true class mix (labels are used for this distance only, after prediction):

| Seed | Days | Estimated prior, mean | median | pi_s, mean | median | Days closer than pi_s |
|---|---|---|---|---|---|---|
| 42 | 55 | 0.6882 | 0.5054 | 1.3300 | 1.3714 | 55 |
| 44 | 55 | 0.7114 | 0.4638 | 1.3520 | 1.3998 | 55 |

## Gap to IMG092+A6 (image head minus the configuration; positive favours the image head)

| Configuration | Seed 42 | Seed 44 |
|---|---|---|
| A8 | +3.3106 (2.7838 to 4.3507) | +3.3627 (2.7669 to 4.4256) |
| A10 | +2.6403 (2.0990 to 3.5519) | +3.1021 (2.4340 to 4.0423) |
| A10_cal | +3.1891 (2.5715 to 4.3287) | +3.4888 (2.8374 to 4.4887) |

IMG092+A6 macro-F1: seed 42 97.1062, seed 44 97.2185.

## Reproduction check

A8 was refitted on the 5 seed-44 outer folds for the noise03 probabilities. Predictions that differ from the cached A8: 0 clean, 0 noise03.

## Limits

- Transductive within a day: predictions need the whole day's crops.
- A10 is selected after seeing results if adopted (Addendum L). The seed-44 rule is only a partial check against this bias.
- The inner score is optimistic in the same way for every alpha, since calibration and offsets are fitted on it.
- noise03 views exist only for training crops, so under noise03 a day's EM sees only those crops.
- No multiplicity correction. No reserved crop was read.
- Seed 44 is a different fold assignment, not a different fitting seed.

## Desktop verification (11 December 2026)

**How this run went.**
- The CLI worker wrote `morphoshift/prior_shift.py`, `morphoshift/tests/test_a10.py` and `run_a10.py`.
- It then stopped at the Addendum L pre-check. The A8 outer field holding probabilities before the offsets is `proba_base`, not `proba`.
- The desktop added a dated correction to the amendment (`3c6d0e2`), changed the one constant `A8_PROBA` to `proba_base`, and ran `check`, `work` and `report` for both seeds. No A10 number existed before the correction.

**Independent recomputation of seed 42.** The desktop wrote its own script with its own BCTS (BFGS in T and b) and its own EM loop. It reused only the data loaders, `families.inner_splits` and the A5 `offsets` module.
- It chose the same α in every fold (50, 200, 200, 25, 400), with the same T to 3 decimals.
- Its predictions agree with `oof_a10_42.csv` on 36,916 of 36,983 crops. The 67 differences come from the looser default tolerance of the desktop's optimiser; the worker's L-BFGS-B tolerance is tighter.
- With the desktop's predictions, the gain is +0.6268 (day-block bootstrap −0.2257 to 1.4504), with 764 fixes and 579 breaks. Rules 1, 3 and 4 still pass, so the verdict does not depend on the optimiser.

**Other checks.**
- The seed 44 refit reproduced A8 exactly in all 5 folds: 0 clean and 0 noise03 prediction differences, and a maximum probability difference of 0.0.
- The pre-checks pass for both seeds after the correction.
- The worker logs contain only the known joblib resource-tracker `KeyError` noise, and no other traceback.

**Reading.**
- **Adoption is by the rules.** It is labelled selected after seeing results.
- **Both seed intervals include zero** (seed 42: −0.21 to 1.53; seed 44: −0.45 to 1.07). Rule 3 passes with little margin.
- **The gain is uneven across folds.** Seed 42 fold 3 loses 1.35, and seed 44 fold 1 loses 1.71.
- **Almost all of the gain comes from the per-day adaptation.** Calibration alone gives +0.12 and −0.13.
- **Calibration error rises** from 0.0044 to 0.0070 (ECE) at seed 42.
- **Per class:**
  - gains: Proboscia +3.1 and Leptocylindrus +2.4, which A9 failed to separate; Scrippsiella +2.7; Tenuicylindrus +2.3; Centric +1.4;
  - losses: curvisetus −2.3 and −3.1; Thalassiosira gravida −1.8 and −1.4.
- **Day mixes:** on every one of the 55 days, the estimated mix is closer to the true mix than the training mix is.
- **Gap to IMG092+A6** narrows from 3.31 to 2.64 at seed 42.

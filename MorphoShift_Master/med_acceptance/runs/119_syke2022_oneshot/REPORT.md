# Run 119: SYKE 2022 one-shot pass, report (8 December 2026)

**What ran.** The pass declared in `117_phase_d_prep/PROTOCOL_SYKE2022_FINAL.md`, copied into `AMENDMENT.md` with the date and time 8 December 2026, 01:23 IST, together with the model list and the frozen-file hashes.
- **Scripts.** `front117.py`, `libworker117.py` and `cpu_shim117.py` are byte-identical to run 117. `score_syke.py` carries only the declared edits (recorded in `config.json`, block `prerun`):
  - the run 118 F2 and F2_TWIN entries from `SCORING_ENTRIES.md`, with F2's three estimator files;
  - F1 and F1_TWIN set to None, because run 118 says "F1 scored: no";
  - the F2 estimator comment corrected (F2 uses its own run 118 estimators, not the run 044 ones; section 3 of the run 117 protocol still carries the old wording, and the scored entries are the binding ones);
  - `predictions.csv` written to disk before any metric.
- **Smoke test.** On the 20 Utö 2021 crops, with the real run 118 files: F2 and F2_TWIN ran, and agreement with run 099 was 19 to 20 of 20.
- **Full pass.** `--full` ran once on the GPU from 01:38:00 to 01:47:35 (575 s, exit 0). It started automatically when run 120 had exited, as the desktop session asked. The first feature chunk was written at 01:38:40, after the amendment. All 17,652 predictions were written at 01:47:31, before the metrics. No out-of-memory error occurred and nothing was resumed. No label, mapping, weight or setting was changed. Nothing was fitted, calibrated or thresholded on SYKE 2022.

**Checks.**
- Before the pass (`proof_before.txt`): proof script `hash ok 28 bad 0`, `compile ok`; run 108 `frozen.json` 12/12; run 118 `frozen.json` 21/21.
- At start, the script's own checks: 097 23/23 and 108 12/12, plus the archive MD5 and the run 117 member lists.
- After the pass (`proof_after.txt`): the same results.
- Cohort: 17,652 mapped crops in 4 Med classes, with no duplicates, no overlap drops and 0 load or measurement failures.
- The library NaN rate is 0.0 and the noise-gated share is 0.0.

The script rewrote `config.json` at its end, so the pre-run record was merged back under `prerun`. `make_tables.py` prints every table below from `metrics.json`; its output is `tables.md`. No number here was typed by hand.

**About every interval in this report.** About 114 samples lie behind the 17,652 crops, and neither bootstrap can resample whole samples. **Both intervals are optimistic (too narrow).** The governing interval is the wider of the image and file-index block intervals, and verdicts use it.

## 1. Metrics (section 6)

Macro-F1 is over the 4 mapped classes, with predictions outside them counted as wrong. ECE and Brier are over all predicted classes.

| Model | Macro-F1 | 95% CI image | 95% CI block | Accuracy | 95% CI image | 95% CI block | Balanced acc. | ECE (15) | Brier | Bray-Curtis | Predicted outside the 4 classes (%) | Descriptive only |
|---|---:|---|---|---:|---|---|---:|---:|---:|---:|---:|---|
| V2 | 67.14 | [66.35, 67.95] | [63.54, 69.76] | 60.03 | [59.31, 60.77] | [55.02, 65.07] | 64.38 | 0.2587 | 0.6403 | 0.3264 | 28.23 | no |
| LIB_R4 | 65.26 | [64.40, 66.10] | [61.86, 67.92] | 57.92 | [57.22, 58.63] | [53.04, 62.74] | 60.41 | 0.2630 | 0.6640 | 0.3346 | 29.71 | no |
| IMG092 | 64.80 | [63.95, 65.61] | [59.16, 68.91] | 61.20 | [60.50, 61.94] | [56.68, 65.75] | 70.05 | 0.2754 | 0.6406 | 0.3083 | 18.99 | no |
| F2 | 68.38 | [67.64, 69.14] | [64.80, 71.17] | 61.05 | [60.36, 61.78] | [55.89, 66.15] | 65.43 | 0.2435 | 0.6150 | 0.3181 | 27.87 | no |
| F2_TWIN | 58.24 | [57.43, 59.05] | [52.48, 62.85] | 57.54 | [56.84, 58.30] | [52.98, 62.09] | 67.21 | 0.3177 | 0.7201 | 0.3500 | 15.30 | no |
| REF044 | 57.09 | [56.20, 57.95] | [53.16, 59.86] | 50.52 | [49.82, 51.26] | [46.18, 54.76] | 53.68 | 0.3062 | 0.7877 | 0.3583 | 32.61 | yes |
| LIB_R0 | 63.46 | [62.59, 64.25] | [59.93, 66.10] | 55.97 | [55.21, 56.71] | [51.23, 60.70] | 60.24 | 0.2750 | 0.6903 | 0.3583 | 30.38 | yes |

The share of predictions outside the four mapped classes is large: 28% for V2 and 19% for IMG092. Most of it comes from *Skeletonema marinoi* (4,128 crops, mapped to Centric_diatoms), which the models often call *Leptocylindrus* (75% of them for V2, 68% for F2, 36% for IMG092, 26% for F2_TWIN). This is why Centric_diatoms recall is low for every model.

### Per-class F1 and recall (F1 / recall, percent)

| Class | Support | V2 | LIB_R4 | IMG092 | F2 | F2_TWIN | REF044 | LIB_R0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Centric_diatoms | 7290 | 39.3 / 26.8 | 41.9 / 29.9 | 54.0 / 41.9 | 41.4 / 28.3 | 51.6 / 38.8 | 37.8 / 27.4 | 37.8 / 25.9 |
| Chaetoceros_spp | 1595 | 59.9 / 74.6 | 61.4 / 74.2 | 66.2 / 92.8 | 56.8 / 69.2 | 54.2 / 92.0 | 57.4 / 67.7 | 55.6 / 72.4 |
| Cryptophyceae | 7543 | 93.1 / 87.7 | 89.6 / 81.9 | 83.0 / 71.0 | 93.7 / 88.6 | 79.5 / 66.1 | 81.4 / 69.2 | 88.9 / 80.6 |
| Pyramimonas_spp | 1224 | 76.2 / 68.5 | 68.2 / 55.6 | 56.0 / 74.4 | 81.6 / 75.6 | 47.6 / 72.1 | 51.7 / 50.4 | 71.6 / 62.2 |

### Predicted label counts (all predicted labels with at least one prediction)

| Predicted label | V2 | LIB_R4 | IMG092 | F2 | F2_TWIN | REF044 | LIB_R0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Centric_diatoms | 2651 | 3128 | 4029 | 2663 | 3669 | 3287 | 2697 |
| Chaetoceros_spp | 2373 | 2258 | 2878 | 2290 | 3815 | 2163 | 2557 |
| Cryptophyceae | 6670 | 6248 | 5362 | 6734 | 4986 | 5283 | 6135 |
| Pyramimonas_spp | 975 | 774 | 2031 | 1045 | 2481 | 1163 | 901 |
| Asterionellopsis_cf._glacialis | 74 | 42 | 20 | 127 | 22 | 69 | 66 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | 233 | 261 | 436 | 316 | 362 | 211 | 233 |
| Haslea_silbo | 1 | 2 | 2 | 4 | 1 | 15 | 9 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | 126 | 282 | 8 | 344 | 11 | 96 | 456 |
| Leptocylindrus_spp | 3166 | 2901 | 1494 | 2865 | 1082 | 3225 | 2500 |
| Proboscia_spp._Rhizosolenia_spp | 3 | 1 | 8 | 3 | 17 | 5 | 1 |
| Prorocentrum_redfieldii | 465 | 870 | 326 | 452 | 313 | 1157 | 969 |
| Scrippsiella_acuminata_like | 152 | 166 | 209 | 96 | 247 | 157 | 168 |
| Tenuicylindrus_belgicus | 374 | 404 | 771 | 333 | 511 | 503 | 612 |
| Thalassionema_spp | 0 | 4 | 3 | 2 | 1 | 2 | 0 |
| Thalassiosira_gravida | 389 | 311 | 75 | 378 | 134 | 316 | 348 |

### Prediction distribution per SYKE folder (top three labels)

| Folder | V2 | LIB_R4 | IMG092 | F2 | F2_TWIN | REF044 | LIB_R0 |
|---|---|---|---|---|---|---|---|
| Centrales_sp | Centric_diatoms 60%; Scrippsiella_acuminata_like 20%; Thalassiosira_gravida 19% | Centric_diatoms 62%; Scrippsiella_acuminata_like 21%; Thalassiosira_gravida 18% | Centric_diatoms 80%; Thalassiosira_gravida 13%; Scrippsiella_acuminata_like 7% | Centric_diatoms 73%; Thalassiosira_gravida 16%; Scrippsiella_acuminata_like 10% | Centric_diatoms 77%; Thalassiosira_gravida 17%; Scrippsiella_acuminata_like 6% | Centric_diatoms 66%; Thalassiosira_gravida 18%; Scrippsiella_acuminata_like 15% | Centric_diatoms 64%; Scrippsiella_acuminata_like 19%; Thalassiosira_gravida 17% |
| Chaetoceros_sp | Chaetoceros_spp 77%; Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus 10%; Leptocylindrus_spp 5% | Chaetoceros_spp 74%; Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus 12%; Leptocylindrus_spp 4% | Chaetoceros_spp 93%; Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus 4%; Pyramimonas_spp 1% | Chaetoceros_spp 72%; Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus 12%; Leptocylindrus_spp 4% | Chaetoceros_spp 92%; Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus 6%; Pyramimonas_spp 1% | Chaetoceros_spp 68%; Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus 12%; Hemiaulus_hauckii_Hemiaulus_sinensis 5% | Chaetoceros_spp 72%; Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus 12%; Leptocylindrus_spp 4% |
| Chaetoceros_sp_single | Chaetoceros_spp 60%; Asterionellopsis_cf._glacialis 25%; Hemiaulus_hauckii_Hemiaulus_sinensis 11% | Chaetoceros_spp 73%; Asterionellopsis_cf._glacialis 14%; Hemiaulus_hauckii_Hemiaulus_sinensis 12% | Chaetoceros_spp 94%; Asterionellopsis_cf._glacialis 3%; Hemiaulus_hauckii_Hemiaulus_sinensis 2% | Chaetoceros_spp 48%; Asterionellopsis_cf._glacialis 38%; Hemiaulus_hauckii_Hemiaulus_sinensis 8% | Chaetoceros_spp 93%; Asterionellopsis_cf._glacialis 4%; Hemiaulus_hauckii_Hemiaulus_sinensis 1% | Chaetoceros_spp 67%; Pyramimonas_spp 19%; Hemiaulus_hauckii_Hemiaulus_sinensis 6% | Chaetoceros_spp 72%; Asterionellopsis_cf._glacialis 13%; Hemiaulus_hauckii_Hemiaulus_sinensis 12% |
| Cryptomonadales | Cryptophyceae 48%; Prorocentrum_redfieldii 25%; Centric_diatoms 21% | Cryptophyceae 37%; Prorocentrum_redfieldii 35%; Centric_diatoms 25% | Prorocentrum_redfieldii 30%; Cryptophyceae 28%; Centric_diatoms 25% | Cryptophyceae 53%; Centric_diatoms 24%; Prorocentrum_redfieldii 22% | Prorocentrum_redfieldii 29%; Cryptophyceae 25%; Pyramimonas_spp 25% | Prorocentrum_redfieldii 40%; Cryptophyceae 30%; Centric_diatoms 24% | Prorocentrum_redfieldii 37%; Cryptophyceae 36%; Centric_diatoms 22% |
| Cryptophyceae-Teleaulax | Cryptophyceae 92%; Prorocentrum_redfieldii 4%; Centric_diatoms 3% | Cryptophyceae 87%; Prorocentrum_redfieldii 9%; Centric_diatoms 4% | Cryptophyceae 75%; Pyramimonas_spp 14%; Centric_diatoms 7% | Cryptophyceae 92%; Prorocentrum_redfieldii 4%; Centric_diatoms 3% | Cryptophyceae 70%; Pyramimonas_spp 20%; Centric_diatoms 5% | Cryptophyceae 73%; Prorocentrum_redfieldii 12%; Centric_diatoms 8% | Cryptophyceae 85%; Prorocentrum_redfieldii 10%; Centric_diatoms 3% |
| Cyclotella_choctawhatcheeana | Chaetoceros_spp 61%; Centric_diatoms 34%; Leptocylindrus_spp 2% | Centric_diatoms 68%; Chaetoceros_spp 30%; Leptocylindrus_spp 2% | Chaetoceros_spp 48%; Centric_diatoms 48%; Pyramimonas_spp 4% | Centric_diatoms 51%; Chaetoceros_spp 43%; Leptocylindrus_spp 3% | Chaetoceros_spp 51%; Centric_diatoms 47%; Pyramimonas_spp 2% | Centric_diatoms 57%; Chaetoceros_spp 36%; Leptocylindrus_spp 4% | Chaetoceros_spp 54%; Centric_diatoms 43%; Leptocylindrus_spp 1% |
| Melosira_arctica | Leptocylindrus_spp 40%; Chaetoceros_spp 30%; Centric_diatoms 14% | Chaetoceros_spp 33%; Leptocylindrus_spp 30%; Centric_diatoms 14% | Chaetoceros_spp 35%; Centric_diatoms 30%; Proboscia_spp._Rhizosolenia_spp 12% | Chaetoceros_spp 44%; Leptocylindrus_spp 26%; Centric_diatoms 14% | Chaetoceros_spp 35%; Centric_diatoms 16%; Proboscia_spp._Rhizosolenia_spp 16% | Leptocylindrus_spp 28%; Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus 21%; Chaetoceros_spp 14% | Chaetoceros_spp 37%; Leptocylindrus_spp 28%; Centric_diatoms 14% |
| Pyramimonas_sp | Pyramimonas_spp 68%; Centric_diatoms 28%; Cryptophyceae 4% | Pyramimonas_spp 56%; Centric_diatoms 39%; Cryptophyceae 5% | Pyramimonas_spp 74%; Centric_diatoms 24%; Cryptophyceae 0% | Pyramimonas_spp 76%; Centric_diatoms 21%; Cryptophyceae 4% | Pyramimonas_spp 72%; Centric_diatoms 27%; Chaetoceros_spp 0% | Pyramimonas_spp 50%; Centric_diatoms 45%; Cryptophyceae 5% | Pyramimonas_spp 62%; Centric_diatoms 33%; Cryptophyceae 4% |
| Skeletonema_marinoi | Leptocylindrus_spp 75%; Chaetoceros_spp 12%; Tenuicylindrus_belgicus 9% | Leptocylindrus_spp 68%; Chaetoceros_spp 14%; Tenuicylindrus_belgicus 10% | Leptocylindrus_spp 36%; Chaetoceros_spp 29%; Tenuicylindrus_belgicus 18% | Leptocylindrus_spp 68%; Chaetoceros_spp 14%; Tenuicylindrus_belgicus 8% | Chaetoceros_spp 51%; Leptocylindrus_spp 26%; Tenuicylindrus_belgicus 11% | Leptocylindrus_spp 76%; Tenuicylindrus_belgicus 12%; Chaetoceros_spp 10% | Leptocylindrus_spp 59%; Chaetoceros_spp 16%; Tenuicylindrus_belgicus 15% |
| Thalassiosira_levanderi | Centric_diatoms 64%; Chaetoceros_spp 23%; Thalassiosira_gravida 10% | Centric_diatoms 71%; Chaetoceros_spp 17%; Thalassiosira_gravida 8% | Centric_diatoms 90%; Chaetoceros_spp 5%; Scrippsiella_acuminata_like 4% | Centric_diatoms 65%; Chaetoceros_spp 22%; Thalassiosira_gravida 10% | Centric_diatoms 87%; Chaetoceros_spp 7%; Scrippsiella_acuminata_like 3% | Centric_diatoms 64%; Chaetoceros_spp 24%; Thalassiosira_gravida 8% | Centric_diatoms 60%; Chaetoceros_spp 27%; Thalassiosira_gravida 9% |

Residual decision share (mean): V2 0.0682, LIB_R4 0.0704, F2 0.0393. Confusion matrices against all predicted classes are in `metrics.json`; every prediction is in `predictions.csv`.

## 2. Verdicts (section 8)

Rows are macro-F1 differences in points. The per-class F1 differences are listed in the order Centric_diatoms, Chaetoceros_spp, Cryptophyceae, Pyramimonas_spp. **Both intervals are optimistic.**

| Comparison | Rule | Difference | CI image | CI block | Governing interval | Per-class F1 differences (Centric_diatoms, Chaetoceros_spp, Cryptophyceae, Pyramimonas_spp) | Same-sign classes (+/-) | Accuracy diff | Verdict |
|---|---|---:|---|---|---|---|---|---:|---|
| V2 minus IMG092 | non_inferiority | +2.34 | [+1.45, +3.24] | [-0.05, +5.54] | [-0.05, +5.54] | -14.7, -6.3, +10.1, +20.2 | 2/2 | -1.17 | non-inferior |
| V2 minus LIB_R4 | superiority | +1.87 | [+1.30, +2.47] | [+0.87, +2.69] | [+0.87, +2.69] | -2.6, -1.5, +3.5, +8.1 | 2/2 | +2.11 | inconclusive |
| F2 minus F2_TWIN | non_inferiority | +10.14 | [+9.28, +10.99] | [+7.41, +13.41] | [+7.41, +13.41] | -10.1, +2.5, +14.1, +34.0 | 3/1 | +3.51 | non-inferior |
| F2 minus V2 | superiority | +1.24 | [+0.68, +1.80] | [+0.61, +1.89] | [+0.61, +1.89] | +2.2, -3.1, +0.5, +5.4 | 3/1 | +1.02 | better |
| LIB_R4 minus IMG092 | descriptive | +0.47 | [-0.54, +1.35] | [-2.05, +3.87] | [-2.05, +3.87] | -12.1, -4.8, +6.6, +12.2 | 2/2 | -3.28 | descriptive |
| V2 minus REF044 | descriptive | +10.05 | [+9.29, +10.82] | [+8.79, +11.72] | [+8.79, +11.72] | +1.5, +2.5, +11.7, +24.5 | 4/0 | +9.52 | descriptive |
| V2 minus LIB_R0 | descriptive | +3.67 | [+3.17, +4.20] | [+3.03, +4.21] | [+3.03, +4.21] | +1.5, +4.3, +4.2, +4.6 | 4/0 | +4.07 | descriptive |

- **Cross-site claim, V2 minus IMG092: non-inferior (passes).** +2.34 points, governing interval [-0.05, +5.54], lower bound above the -1.0 margin. The image interval alone is [+1.45, +3.24]; the block interval is wider and governs. The per-class differences split 2 to 2: V2 is clearly better on Cryptophyceae (+10.1) and *Pyramimonas* (+20.2), and clearly worse on Centric_diatoms (-14.7) and *Chaetoceros* (-6.3). On accuracy V2 is 1.17 points lower, because the two large classes weigh more there. The non-inferiority rule does not use the sign rule, so this is a pass. The class split shows the result rests on two classes in each direction.
- **Repair confirmation, V2 minus LIB_R4: inconclusive (does not pass).** +1.87 points, governing interval [+0.87, +2.69], above 0. Only 2 of the 4 per-class differences are positive (Cryptophyceae +3.5, *Pyramimonas* +8.1; Centric_diatoms -2.6, *Chaetoceros* -1.5), short of the 3 the sign rule requires. The repair is not confirmed. Phase C had found no difference, so a null result was the expected outcome. The macro-F1 gain is real in this set but rests on two classes.
- **F2 against its twin, F2 minus F2_TWIN: non-inferior (passes).** +10.14 points, governing interval [+7.41, +13.41]. The twin is much weaker here (58.24); 3 of 4 classes favour F2, and Centric_diatoms favours the twin (-10.1).
- **F2 against LIB-R4 v2, F2 minus V2: better (passes).** +1.24 points, governing interval [+0.61, +1.89], above 0. 3 of 4 classes are positive (Centric_diatoms +2.2, Cryptophyceae +0.5, *Pyramimonas* +5.4; *Chaetoceros* -3.1), so the sign rule is met. Accuracy is 1.02 points higher, the residual share is lower (0.0393 against 0.0682), and calibration is better (ECE 0.2435 against 0.2587; Brier 0.6150 against 0.6403). Under the protocol this is a pass for F2 on SYKE 2022. Note that Cryptophyceae's +0.5 counts towards the 3 of 4, so the sign rule is met by a small margin. Whether F2 replaces LIB-R4 v2 is a decision for the desktop session under the roadmap's adoption and switch rules; this report makes no switch.
- **Tier B (macro-F1 at least 82.0, point estimate): missed by V2 (67.14) and F2 (68.38).** Caveat: Kraft's 0.82 is a weighted F1 on a natural-sample evaluation set, not a macro-F1 on four mapped classes of a curated set, so meeting or missing it compares two different measures.
- **Descriptive (no pass or fail).**
  - LIB_R4 minus IMG092: +0.47 [-2.05, +3.87].
  - V2 minus REF044: +10.05 [+8.79, +11.72], all 4 classes positive.
  - V2 minus LIB_R0: +3.67 [+3.03, +4.21], all 4 classes positive.
  - Accuracy differences are in the table.

**S1, the three genus-level classes** (*Chaetoceros*, *Pyramimonas*, Cryptophyceae; n = 10,362; descriptive), macro-F1:

- V2: 84.98
- LIB_R4: 81.25
- IMG092: 78.46
- F2: 85.81
- F2_TWIN: 74.35
- REF044: 71.24
- LIB_R0: 81.64

Without Centric_diatoms, V2 leads IMG092 by 6.5 points and F2 leads F2_TWIN by 11.5 points.

## 3. Context, with caveats

Kraft et al. 2022 report a weighted F1 of 0.95 for their CNN on this data set. It is context only: their split (stratified 60/20/20) was not published and cannot be recovered, their F1 is weighted, and their test set was padded 50/50 with unclassifiable images. They also trained on this set, while every model here is zero-shot, trained only on the Mediterranean data. The two numbers are not comparable.

## 4. Caveats

- **The intervals are optimistic.** About 114 samples lie behind the set and no bootstrap can resample them. The block bootstrap assumes that consecutive file indices come from few samples; that is an assumption, not a known fact.
- SYKE 2022 is a curated training set from 2016 to 2019, not a run of whole natural samples, so the class balance is not a natural one.
- Centric_diatoms pools five SYKE folders. *Skeletonema marinoi* is most of it, and all models struggle with it. The Centric_diatoms result is largely a *Skeletonema* result.
- Scoring SYKE 2022 also uses up DAPlankton SEA IFCB as an independent test, because SEA IFCB is a resized copy of 31 SYKE 2022 classes (run 117).
- With seven models and seven comparisons and no multiplicity adjustment, a single marginal result such as the sign-rule count for F2 minus V2 should be weighed with that in mind.

## 5. Deviations from the protocol

None in data, mapping, models, settings, criteria or order. Procedural notes:
- The `config.json` pre-run block was merged back after the script overwrote the file.
- The protocol's section 3 says F2 uses the run 044 estimators. The scored F2 entry uses its own run 118 estimators, as run 118 required, and the script comment was corrected; the protocol file in run 117 was left unchanged.
- The app's keep-awake request was refused by the permission classifier. The pass ran as a background task, and its log shows no gap or interruption.

## Files

- `AMENDMENT.md`, `config.json`, `check_frozen_108_118.py`, `proof_before.txt`, `proof_after.txt`
- `full_stdout.txt`, `run_log.txt`, `predictions.csv`, `metrics.json`, `tables.md` (from `make_tables.py`)
- `smoke_uto/`, `work/` (feature chunks)
- Scripts: `score_syke.py`, `front117.py`, `libworker117.py`, `cpu_shim117.py`

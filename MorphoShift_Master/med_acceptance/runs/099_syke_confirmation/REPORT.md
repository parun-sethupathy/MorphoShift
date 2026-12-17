# Run 099 · external cross-site confirmation on SYKE Utö 2021 (Baltic Sea IFCB)

**Date:** 3 December 2026.

**Design:** [AMENDMENT.md](AMENDMENT.md). It was written before any Utö image was decoded, and it includes the §4.1 declared deviation in the interval code.

**The test:**
- Frozen models: `LIB-R4`, `LIB-R0`, `REF044`, `NOGRAY086`, `IMG090`, `IMG092`. No refit, tuning or calibration.
- All 23 checked hashes in `097_reserved_test/frozen.json` matched.
- Cohort: **36,922 crops** in 58 IFCB sample bins, unit IFCB114, Utö station, 2021.
- Load or measurement failures: 0. Exact-duplicate groups touching mapped crops: 0. Library NaN rate: 0.
- Runtime: 1,165 s.
- SYKE 2022 is untouched. It is kept for a future repair confirmation.

**Run by:** a subagent. I (the main session) checked the numbers against `metrics.json` and wrote this report. The subagent's tool policy did not allow it to write the report.

## Classes scored (mapped by taxonomy, fixed before scoring)

| Med class | Utö folders | Crops |
|---|---|---:|
| Cryptophyceae | Cryptophyceae-Teleaulax, Cryptomonadales | 17,477 |
| Centric_diatoms | Skeletonema_marinoi (7,402), Thalassiosira_levanderi, Cyclotella, Melosira, Centrales_sp | 9,759 |
| Pyramimonas_spp | Pyramimonas_sp | 8,422 |
| Chaetoceros_spp | Chaetoceros_sp, Chaetoceros_sp_single | 1,264 |

The models still predict all 15 Med classes. A prediction outside these 4 counts as wrong.

## Primary result

**`LIB-R4` beats `REF044`: +2.82 macro-F1 (95% bin-paired interval 1.79 to 4.05).** The lower bound is above 0, so superiority holds, as pre-declared. Against REF044 it makes 2,652 fixes and 1,126 breaks.

## All models

| Model | Macro-F1 | Accuracy | ECE (15 bins) | Brier | Predicted outside the 4 classes |
|---|---:|---:|---:|---:|---:|
| **LIB-R4** | **57.25** | **58.69** | **0.267** | **0.657** | 23.1% |
| LIB-R0 | 56.24 | 58.74 | 0.271 | 0.663 | 23.8% |
| REF044 | 54.43 | 54.56 | 0.303 | 0.743 | 23.6% |
| NOGRAY086 | 54.55 | 54.77 | 0.304 | 0.743 | 23.9% |
| IMG090 (image-only, matched) | 57.19 | 51.58 | 0.336 | 0.788 | 17.4% |
| IMG092 (image-only, full data) | 54.82 | 52.25 | 0.347 | 0.790 | 17.2% |

## Paired comparisons (macro-F1, 2,000 bin draws, seed 42; §4.1 interval)

| Comparison | Change | 95% interval |
|---|---:|---|
| **LIB-R4 − REF044 (primary)** | **+2.82** | **1.79 to 4.05** |
| LIB-R0 − REF044 (library effect) | +1.80 | 1.15 to 2.53 |
| LIB-R4 − LIB-R0 (residual effect) | +1.02 | 0.28 to 1.99 |
| IMG090 − LIB-R4 | −0.06 | −1.99 to 1.62 (tie) |
| IMG092 − LIB-R4 | −2.43 | −4.81 to 0.20 |
| NOGRAY086 − REF044 | +0.12 | −0.03 to 0.25 |

### Accuracy (post-hoc, descriptive)

These are not in the amendment. They come from `posthoc_accuracy.py`, using the same bin bootstrap.

| Comparison | Change | 95% interval |
|---|---:|---|
| LIB-R4 − IMG090 | **+7.10** | 1.96 to 11.71 |
| LIB-R4 − IMG092 | **+6.44** | 2.60 to 11.03 |
| LIB-R4 − REF044 | +4.13 | 3.15 to 5.19 |

### Sensitivity S1 (Chaetoceros, Pyramimonas and Cryptophyceae only; the broad Centric class dropped)

- **Macro-F1:** LIB-R4 76.25, IMG090 75.71, IMG092 75.68, LIB-R0 75.34, REF044 72.60.
- **LIB-R4 − REF044:** +3.65 (2.59 to 5.10).
- **IMG090 − LIB-R4:** −0.54 (−2.94 to 1.72), a tie.

## Per-class F1

| Class | REF044 | LIB-R4 | IMG090 |
|---|---:|---:|---:|
| Cryptophyceae | 80.04 | **84.53** | 72.89 |
| Pyramimonas_spp | 72.48 | 73.79 | 64.51 |
| Chaetoceros_spp | 44.13 | 46.73 | **62.81** |
| Centric_diatoms | 21.08 | 23.94 | **28.54** |

## Interpretation

1. **The library gain transfers across sites.** Utö is a different sea (brackish Baltic), a different IFCB unit and different species within the mapped genera, and LIB-R4 still beats the old CBM. The gain is +2.82 here, against +4.04 on the Med reserved test. Both the library (+1.80) and the residual (+1.02) contribute.
2. **Under this site shift, the image-only advantage disappears.** On Med reserved, IMG090 led by 6.6 points. Here it ties on macro-F1, and LIB-R4 is **more accurate (+7.1) and better calibrated** (ECE 0.267 against 0.336; Brier 0.657 against 0.788). The full-data image model IMG092 is no better.
   - **Reading:** named shape measurements degrade less than end-to-end image features when the instrument and ecosystem change. This is one external site, so treat it as a strong hint, not a law.
3. **The two kinds of model win on different classes.** LIB-R4 wins on Cryptophyceae and Pyramimonas, both small flagellates where size and shape measurements carry the label. IMG090 wins on Chaetoceros and Centric diatoms.
4. **Absolute scores are low for every model.**
   - About 23% of LIB-R4 predictions fall outside the 4 scored classes.
   - **Skeletonema marinoi** (7,402 crops) is a chain-forming centric diatom that the Med training data never showed. LIB-R4 calls 5,232 of these crops Leptocylindrus and 993 Tenuicylindrus, and only 2 Centric. IMG090 calls 1,005 Centric and 3,635 Tenuicylindrus. This depresses Centric_diatoms F1 for every model, and LIB-R4 most of all.
   - The result is a relative comparison under shift, not a deployable Baltic classifier.
5. **Calibration is poor for all models off-site** (ECE 0.27–0.35). Probability outputs need recalibration before any abundance use at a new site.

## Caveats

- The accuracy comparison is post-hoc and weighted by class frequency: Cryptophyceae is 47% of crops. Macro-F1 is the pre-declared metric, and on it LIB-R4 ties the image-only model.
- The Centric_diatoms mapping is a taxonomic judgment call. S1 removes it, and the conclusions hold.
- No recorded IFCB features exist for this data, so there is no intervention test.
- One external site and one year.

## Files

| File | What it holds |
|---|---|
| `metrics.json` | All scores, comparisons, S1, per-folder predictions, residual shares |
| `predictions.csv` | Per-crop predictions, all 6 models |
| `posthoc_accuracy.json` | Accuracy intervals |
| `run_log.txt` | The pass log |
| `config.json` | Hashes |

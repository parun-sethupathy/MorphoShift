# Run 100 · external cross-site test on WHOI-Plankton 2014 (Martha's Vineyard IFCB)

**Date:** 3 December 2026.

**Design:** [AMENDMENT.md](AMENDMENT.md), written before any image was decoded.

**The test:**
- Frozen models only: no refit, tuning or recalibration.
- All 23 frozen hashes matched. The zip SHA-256 matched. The bootstrap self-test passed.
- Data: `external_data/WHOI_Kaggle_2014/whoi_plankton_2014_kaggle.zip`, a third-party Kaggle copy with licence "Unknown". See `external_data/WHOI_Kaggle_PROVENANCE.md`.
- Cohort: **8,647 crops** in 71 sample bins. By instrument: IFCB5 6,907 and IFCB1 1,740.
- Load failures: 0. Duplicates: 0. The 6,000 class cap never applied, and the 2013 fallback did not trigger.
- Runtime: 672 s.

**Run by:** a subagent. I (the main session) checked the numbers against `metrics.json` and wrote this report.

**Declared deviations (fixed before decoding):**
- The 2014 zip holds both IFCB1 and IFCB5. The provenance note first said IFCB1 only, and it is now corrected. Both instruments form the primary cohort, and IFCB1 alone is sensitivity S2.
- Classes under 30 crops are removed from every metric.

## Classes

| Med class | WHOI folder | Crops | Note |
|---|---|---:|---|
| Leptocylindrus_spp | Leptocylindrus | 4,246 | |
| Proboscia/Rhizosolenia | Rhizosolenia | 2,199 | |
| Chaetoceros_spp | Chaetoceros | 1,871 | |
| Prorocentrum_redfieldii | Prorocentrum | 168 | Species vs genus: judgment call |
| Asterionellopsis_cf._glacialis | Asterionellopsis | 128 | Species vs genus: judgment call |
| Thalassionema_spp | Thalassionema | 35 | Small |
| Pyramimonas_spp | Pyramimonas_longicauda | 21 | Removed (fewer than 30) |

Thalassiosira is excluded because the genus spans T. gravida and Centric_diatoms. The Chaetoceros variants and L. mediterraneus are also excluded.

## Primary result

**`LIB-R4` beats `REF044`: +12.19 macro-F1 (95% bin-paired interval 9.06 to 15.29).** Superiority holds. Against REF044 it makes 1,041 fixes and 531 breaks.

## All models

| Model | Macro-F1 | Accuracy | ECE | Predicted outside mapped classes |
|---|---:|---:|---:|---:|
| **LIB-R4** | **53.89** | **32.12** | **0.503** | 59.8% |
| LIB-R0 | 51.60 | 31.59 | 0.526 | 60.6% |
| REF044 | 41.70 | 26.22 | 0.512 | 63.5% |
| IMG090 | 53.17 | 24.74 | 0.687 | 72.2% |
| IMG092 | 55.06 | 26.00 | 0.683 | 71.1% |

## Comparisons (2,000 bin draws, seed 42; out-of-set predictions count as wrong)

| Comparison | Change | 95% interval |
|---|---:|---|
| **LIB-R4 − REF044 (primary)** | **+12.19** | **9.06 to 15.29** |
| LIB-R0 − REF044 (library) | +9.90 | 6.22 to 13.56 |
| LIB-R4 − LIB-R0 (residual) | +2.29 | 0.51 to 4.14 |
| IMG090 − LIB-R4 | −0.72 | −3.91 to 2.84 (tie) |
| IMG092 − LIB-R4 | +1.16 | −2.04 to 4.82 (tie) |
| Accuracy LIB-R4 − IMG090 (pre-declared here) | **+7.38** | 2.16 to 12.15 |
| Accuracy LIB-R4 − IMG092 | **+6.12** | 1.27 to 10.42 |
| Accuracy LIB-R4 − REF044 | +5.90 | 4.21 to 7.92 |

## Sensitivities

- **S1, judgment-call classes dropped** (Chaetoceros, Leptocylindrus, Rhizosolenia, Thalassionema; 8,351 crops):
  - LIB-R4 − REF044: +5.17 (2.09 to 8.57).
  - IMG090 − LIB-R4: +0.70 (−3.25 to 5.47), a tie.
  - The primary gain shrinks but stays positive.
- **S2, IFCB1 only** (4 classes; 1,720 crops in 22 bins):
  - LIB-R4 − REF044: +15.25 (7.64 to 21.22).
  - **IMG090 − LIB-R4: −12.05 (−15.96 to −5.17)**, so LIB-R4 beats the image-only model.
  - IMG092 − LIB-R4: −7.76 (−11.69 to −0.87).
  - On this subset the residual does not help: LIB-R4 − LIB-R0 is −2.30.

## Per-class F1

| Class | REF044 | LIB-R4 | IMG090 |
|---|---:|---:|---:|
| Prorocentrum | 49.37 | **74.47** | 70.23 |
| Proboscia/Rhizosolenia | 54.91 | **68.48** | 34.43 |
| Thalassionema (35) | 51.85 | 55.17 | **72.46** |
| Asterionellopsis | 25.81 | 52.97 | 52.31 |
| Chaetoceros | 40.15 | 40.96 | **73.93** |
| Leptocylindrus | 28.11 | **31.29** | 15.68 |

## Interpretation

1. **The library gain transfers again, and here it is larger.** The gain is +12.19 at WHOI, +2.82 on Baltic SYKE and +4.04 on Med reserved. Most of it comes from the library (+9.90).
2. **The image-only advantage disappears again.** The macro-F1 tie with both black boxes repeats the SYKE result. LIB-R4 is again clearly more accurate (+7.4) and better calibrated (ECE 0.50 against 0.69). On the older IFCB1 instrument alone, LIB-R4 beats the image-only model outright.
3. **The two kinds of model win on different classes.**
   - LIB-R4 wins on elongated or solitary forms where the shape library carries the label: Rhizosolenia (+34 over IMG090), Prorocentrum and Leptocylindrus.
   - The black box wins on Chaetoceros (setae) and Thalassionema. Setae are a known library weakness.
4. **The shift is severe for every model.** Accuracy is 25–32%, and 60–72% of predictions fall outside the mapped classes. Most WHOI Leptocylindrus crops (3,111 of 4,246) are called Tenuicylindrus, a morphologically similar Med genus.
   - **Reading:** these are relative comparisons under shift. No model is usable at WHOI without retraining.
5. **Calibration is very poor off-site** (ECE 0.49–0.69) for all models.

## Caveats

- Third-party mirror with an unknown licence. Cite the original WHOI-Plankton and Orenstein et al. 2015.
- Two of six classes are species-vs-genus judgment calls. S1 removes them, and the gain holds.
- Thalassionema has only 35 crops.
- Comparable published numbers (Orenstein 2015: random forest, 90.8% accuracy on the 2014 year) cover all WHOI classes after training at WHOI. They are not comparable to a zero-shot cross-site test.

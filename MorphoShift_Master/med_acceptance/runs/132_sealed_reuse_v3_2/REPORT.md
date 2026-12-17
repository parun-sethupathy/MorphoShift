# Run 132 report: v3.2 on the sealed test (single pre-specified reuse)

Scored once on 16 December 2026 under AMENDMENT.md (commit d62dcd7) and Erratum 1 (commit 7ec0114), both committed before scoring.

**Label: single pre-specified reuse of the sealed test; the design of v3.2 followed the run 097 result.** It is not an independent held-out score. Run 131 (new Naples days) stays the confirmatory test.

## Checks

- Frozen files: 104 checked against the run 108, 122 and 126 `frozen.json` files, 0 mismatches.
- Crops: 11,223 on 17 station-days, 0 failed.
- check1: IMG092 recomputed from the new features agrees with the stored run 097 predictions on 99.96% of crops; maximum absolute difference of the single-view features against the run 097 cache 0.031. Passed (threshold 99.5%).
- The stored run 097 scores reproduce exactly: LIB-R4 87.45, IMG090 94.05, IMG092 94.64, REF044 83.42.

## Headline

**v3.2: 90.65 macro-F1 (95% station-day interval 87.15 to 93.70), accuracy 93.97%.** The registered prediction was 89.0 to 90.5 (point 89.7); the result is 0.15 above the band and below the 91.5 flag for possible inflation from design knowledge.

## All models (11,223 crops, 17 station-days)

| Model | Macro-F1 | 95% interval | Accuracy | ECE | Brier |
|---|---|---|---|---|---|
| **v3.2 (headline)** | **90.65** | 87.15 to 93.70 | **93.97** | 0.012 | 0.091 |
| v3 | 90.08 | 84.24 to 93.02 | 93.37 | 0.006 | 0.102 |
| LIB-R4 v2 | 87.79 | 81.89 to 91.06 | 91.26 | 0.011 | 0.128 |
| LIB-R4 (run 097, original pre-registered headline) | 87.45 | 82.09 to 91.00 | 91.26 | 0.012* | 0.131* |
| Earlier concept model REF044 (run 097) | 83.42 | 75.96 to 85.87 | 87.29 | 0.008* | 0.191* |
| Image-only twin IMG090 (run 097) | 94.05 | 88.13 to 95.93 | 95.77 | 0.023* | 0.069* |
| Image network IMG092 (run 097) | 94.64 | 89.25 to 96.49 | 95.96 | 0.022 | 0.065 |
| Image network + 8 views IMG092+A6 | 95.70 | 90.56 to 97.55 | 96.56 | 0.016 | 0.055 |

*From the run 097 metrics file (stored predictions carry no probabilities here).

## Paired differences (station-day block bootstrap, 2,000 draws, seed 42)

| Comparison | Difference | 95% interval | Fixes | Breaks |
|---|---|---|---|---|
| v3.2 − LIB-R4 | **+3.20** | +1.99 to +6.07 | 474 | 170 |
| v3.2 − LIB-R4 v2 | +2.86 | +2.23 to +5.59 | 466 | 162 |
| v3.2 − v3 | +0.57 | −0.01 to +3.21 | 174 | 107 |
| v3.2 − IMG090 (image-only twin) | −3.40 | −4.84 to +0.10 | 253 | 455 |
| v3.2 − IMG092 | −3.99 | −5.57 to −0.97 | 234 | 458 |
| **v3.2 − IMG092+A6 (gap to the image head)** | **−5.05** | −6.74 to −2.47 | 198 | 489 |

## Per-class F1

| Class | LIB-R4 | v3.2 | IMG092+A6 |
|---|---|---|---|
| Asterionellopsis | 97.34 | 97.98 | 99.73 |
| Centric diatoms | 92.78 | 96.18 | 93.12 |
| C. curvisetus / pseudocurvisetus | 69.53 | 75.14 | 81.86 |
| Chaetoceros spp. | 90.31 | 93.42 | 95.67 |
| Cryptophyceae | 97.78 | 98.83 | 99.47 |
| Haslea | 100.00 | 100.00 | 100.00 |
| Hemiaulus | 91.02 | 95.68 | 99.68 |
| Leptocylindrus | 93.90 | 95.07 | 99.27 |
| Proboscia / Rhizosolenia | 73.56 | 79.43 | 91.78 |
| Prorocentrum | 92.53 | 95.78 | 98.49 |
| Pyramimonas | 55.43 | 64.90 | 81.38 |
| Scrippsiella | 66.39 | 73.19 | 98.15 |
| Tenuicylindrus | 97.27 | 96.95 | 98.49 |
| Thalassionema | 99.18 | 99.66 | 99.93 |
| Thalassiosira | 94.82 | 97.57 | 98.47 |

v3.2 is above LIB-R4 in 13 of 15 classes (equal for Haslea, −0.32 for Tenuicylindrus) and above the image head only for Centric diatoms.

## Reading

- v3.2 is the best glass-box model on the sealed days: +3.20 over the original headline, interval above zero.
- The drop from cross-validation (seed 42) to the sealed test was −3.82 for v3.2 (94.47 to 90.65), −3.72 for v3 and −4.79 for LIB-R4 v2, against −1.41 for the image head (97.11 to 95.70). The prediction assumed a glass-box drop of 4.0 to 5.1; v3.2 dropped slightly less.
- The gap to the image head (−5.05) is wider than in cross-validation (−2.64), because the image head also improved with eight views. Against the original image-only twin the gap narrows from −6.60 (LIB-R4) to −3.40.
- The day-level step changed 337 predictions relative to v3 (174 fixes, 107 breaks). The sealed batches hold only the 15 modelled classes, so this step is mildly optimistic here, as noted in the amendment.
- The largest remaining errors are in Pyramimonas, Scrippsiella and the C. curvisetus pair.

Files: `predictions.csv` (per crop, all models), `metrics.json`, `run_log.txt`, `work/check1.json`, `work/hashes.json`.

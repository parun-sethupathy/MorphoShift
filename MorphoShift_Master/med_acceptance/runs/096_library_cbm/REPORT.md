# Run 096 · measurement-library CBM: one-shot development scoring

**Date:** 3 December 2026. The design is in [AMENDMENT.md](AMENDMENT.md), written and hashed before scoring.

**Decision: `LIB-R4` is PROMOTED.** All five pre-declared rules hold. It becomes the new primary candidate. Reserved evaluation needs its own §7.2 step 10 amendment and has not been done. Both reserves stay sealed.

## What was scored

`LIB-R4` combines:
- the run 044 measurement estimator, unchanged (16 estimates + 7 direct);
- 23 named library measurements computed directly from pixels (contour 8, skeleton 6, chain periodicity 5, symmetry 4);
- 4 residual principal components;
- an EBM with 3 interactions, trained on recorded values from all 27,385 training crops.

It was scored once, on the 9,598 development crops (13 station-days).

## Results (development, macro-F1)

| Model | Macro-F1 | Accuracy |
|---|---:|---:|
| `REF044`: frozen primary (promotion baseline) | 88.19 | 88.72 |
| `H23`: same head recipe, 23 inputs, all training crops | 86.95 | 88.17 |
| `FULL092`: run 092 refit | 88.93 | 89.22 |
| `LIB-R0`: 23 + library, no residual | 90.84 | 91.23 |
| **`LIB-R4`: 23 + library + 4 residual terms** | **91.47** | **92.37** |
| `LIB-R4`, with the 16 estimates replaced by recorded values | 93.52 | 93.64 |
| `IMG090`: matched image-only | 96.16 | 97.25 |
| `IMG092`: full-data image-only | 96.75 | 97.42 |

Paired station-day intervals use 2,000 draws, seed 42:

| Comparison | Change | 95% interval | Fixes / breaks |
|---|---:|---|---|
| **LIB-R4 vs REF044** | **+3.28** | **2.53 to 5.41** | 508 / 157 |
| LIB-R4 vs H23 (library + residual effect, matched head recipe) | +4.52 | 3.60 to 6.82 | 535 / 132 |
| LIB-R4 vs LIB-R0 (residual effect) | +0.63 | −0.28 to 1.09 | 217 / 107 |
| H23 vs REF044 (refit without the library) | −1.24 | −2.15 to −0.52 | 163 / 215 |
| Intervention: true − estimated inputs on LIB-R4 | +2.05 | 0.51 to 4.54 | 277 / 155 |
| IMG090 vs LIB-R4 (remaining gap) | +4.69 | 2.68 to 9.37 | — |

## Promotion rules

| Rule | Result |
|---|---|
| 1. At least +1.0 over REF044, lower bound > 0 | **pass**: +3.28, lower bound 2.53 |
| 2. Concept error no more than 5% worse | **pass**: identical estimator, normalized MAE 0.2469 for both |
| 3. Fixes > breaks against REF044 | **pass**: 508 > 157 |
| 4. Intervention does not lower F1 | **pass**: +2.05, lower bound 0.51 |
| 5. Mean residual decision share ≤ 10% | **pass**: 7.1%; per predicted class 4.5% (Centric) to 9.0% (Chaetoceros spp.) |

## Per-class F1 against REF044

| Class | Change |
|---|---:|
| Chaetoceros curvisetus | +7.44 |
| Asterionellopsis | +7.24 |
| Pyramimonas | +5.89 |
| Centric diatoms | +5.13 |
| Scrippsiella | +4.91 |
| Thalassionema | +4.65 |
| Chaetoceros spp. | +4.28 |
| Proboscia | +3.62 |
| Hemiaulus | +2.06 |
| Leptocylindrus | +1.68 |
| Tenuicylindrus | +1.16 |
| Prorocentrum | +0.78 |
| Thalassiosira | +0.32 |
| Haslea | +0.15 |
| Cryptophyceae | −0.10 |

14 of 15 classes improve.

**Main confusions:**
- **Chaetoceros spp. → Asterionellopsis:** 125 errors under REF044, now nearly gone.
- **Centric → Scrippsiella:** reduced from 181 to 134.
- **Chaetoceros spp. → curvisetus:** still the largest error, 325 against 340. The library separates them only slightly.

## Interpretation

1. **The library carries the gain.**
   - Refitting the 23-input head on all training crops alone *lost* 1.24 points: H23 has no noise augmentation, unlike run 044.
   - The same recipe with the library gains +4.52 over H23 and +3.28 over the frozen primary.
   - This matches the training-fold estimate (+3.95 vs RE). Development reproduced the novelty-search result.
2. **The residual is not material on development:** +0.63, with the interval spanning 0. On training folds it was +0.86 (lower bound 0.21). The paper should present it as an optional, audited extra, not a required part.
3. **Interventions work better here than on the training folds.** Correcting the 16 estimates gives +2.05 with a positive lower bound.
4. **The gap to image-only is 4.69** (2.68 to 9.37), down from 7.97 for run 044. The 95% target is not reached.

## Limits

- Development informed earlier project decisions (§4.1), so this is a promotion check, **not** a final test.
- Noise and motion stress conditions were not assessed. The library would need recomputing on the stress views.
- Residual share is an upper bound: pair terms that touch a residual count fully.
- The residual's training regression used run 094's cross-fitted estimates (declared in amendment §8).

## Verification and provenance

- **Gates:** all ten passed (`run_log.txt`). They include:
  - the split hash;
  - no reserved ROI;
  - development features equal the 008 cache;
  - run 044 inputs reproduce all 9,598 stored reference predictions;
  - library order and NaN rate.
- **Reproduction:** `run.py --verify` reloaded `models.joblib` and reproduced `predictions.csv` exactly (`verify_log.txt`).
- **Hashes:** `config.json` records the hashes of the amendment, code, libraries (training hash unchanged: `bcea06e6…`) and estimates.
- **Runtime:** 204 s, plus 429 s for the development library.
- **Files:** `metrics.json`, `predictions.csv`, `models.joblib`, `config.json`.

## Next (not started)

1. **A §7.2 step 10 amendment for the reserved test:** LIB-R4 as primary, run 044 as secondary or historical, plus the image-only comparators. Then freeze hashes, build and validate a batch evaluator against these development predictions, and stream all 11,223 reserved crops once.
2. **Stress robustness:** recompute the library on the noise and motion views.
3. **Optional:** the DCCM cell-count benchmark (hand counts).

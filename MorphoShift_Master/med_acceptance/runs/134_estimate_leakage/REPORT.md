# Run 134 report: estimate-leakage control (plan C3, reduced)

- **Date:** 16 December 2026.
- **Amendment:** `AMENDMENT.md`, commit 2450ba0, committed before the script ran.
- **Data:** the 27,385 training crops (42 days) only.
- **Not read:** the split manifest, sealed rows and recorded IFCB values.

## Result

**Verdict (pre-specified rule): material leakage signal.** On both splits, L ≥ 2.0 and its lower bound is above 0.

| Split | M | E | M+D | M+D̃ | **L = M+D − M+D̃** | E − M | M+D̃ − M |
|---|---|---|---|---|---|---|---|
| seed 42 stratified | 83.13 | 87.27 | 90.19 | 82.58 | **7.61 (6.66 to 11.42)** | 4.14 (2.96 to 7.54) | −0.55 (−0.95 to −0.28) |
| repeat, seed 44 random | 82.10 | 88.31 | 90.21 | 81.26 | **8.95 (8.06 to 11.66)** | 6.21 (5.18 to 8.30) | −0.84 (−1.16 to −0.52) |

Values are pooled out-of-fold macro-F1 over the 15 classes. Intervals are paired day-bootstrap 95% intervals (2,000 draws, seed 42).

**Arms:**
- **M:** the 16 traits measured from pixels.
- **E:** the 16 image-regressed estimates.
- **D:** E minus a ridge prediction of E from M, fitted on each fold's fitting rows.
- **D̃:** D permuted across crops.

**Reading:**
- The part of each estimate that the pixel measurements do not explain linearly carries about 8 points of macro-F1 of class information.
- The estimates alone beat direct measurement of the same 16 traits by 4.1 and 6.2 points.
- Adding 16 permuted columns costs 0.6 and 0.8 points. So the gain from D is not a column-count effect.

## Interpretation (limits stated in the amendment, section 4)

1. **Leakage or denoising.** This control cannot tell them apart. D may hold image information beyond the named trait (leakage). It may also hold a better estimate of the trait than the pixel measurement (denoising). The size of the effect makes pure denoising implausible but does not rule it out: E beats its own regression target by 4 to 6 points, and M+D reaches 90.2, against 87.3 for E and 83.1 for M. **Either way, the run 094 estimation contrast (E against recorded values, −2.47 and −2.78) is not a clean measure of estimation loss.** The estimates carry class information that the traits they name do not.
2. **Linear ĝ.** A non-linear relation between E and M is left in D, which pushes L upward. The size of this effect is not measured.
3. **M is not the recorded value.** M is the run 121 pixel measurement, not the IFCB recorded value in Table 4. Here M scores 83.1 with 16 inputs. Run 094's recorded arm scored 86.66, but with 23 inputs.
4. **E arm differs from run 094's E arm.** Here E is the 16 estimates alone. Run 094's E arm added the 7 direct inputs and scored 89.13 on seed 42. The two numbers are not comparable, and run 094 was not reproduced; the amendment's reproduction check covers only the fold partition.
5. **Convergence.** The saga solver hit max_iter (2000) 5 times across the 240 fits (24 arm-folds × 9 inner fits + 1 refit; see `run.log`). Run 094's head has the same settings, and they are unchanged as pre-specified.

## Checks passed

- The fold partition was recovered from the cache on both splits: each row was assessed exactly once, and no day falls on both sides of any outer fold.
- All 27,385 training ROIs were found in the pixel-measurement cache, all with role `train` and no missing values.
- The column order matches the model schema.
- The path lock refused `reserved`, `097_` and `split_manifest`, and no path hit it.

## Consequence for the manuscript

No score changes. The wording changes:
- **Sections 3.5 and 4.1 and the abstract:** the estimation contrast is not a measure of estimation loss, because the estimates carry class information beyond their named traits (run 134).
- **Sections 4.3 and 6:** the concept-level explanations are weaker. An estimate named "Area" also carries non-area class evidence. Intervening on an estimate therefore does not intervene on the trait alone.
- **ESM:** add a section S15 with this table.

## Files

- **`run134.py`:** the script.
- **`metrics.json`:** all numbers and the chosen C values.
- **`run.log`:** stdout and warnings.
- **`work_predictions.csv`:** out-of-fold predictions, training rows only. Not committed because of its size (6.8 MB).

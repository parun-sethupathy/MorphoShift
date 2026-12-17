# Run 112 report: exact WHOI22 (Sosik & Olson 2007 supplement split), Track A

Date: 6 December 2026. Protocol: `AMENDMENT.md` (16:05, before the first image feature file at 16:08 and `metrics.json` at 16:21). All numbers: `metrics.json`; predictions: `predictions_*.csv`; script and amendment hashes: `config.json`. The chain took 923 s. Label: "WHOI22 (Sosik & Olson 2007 supplement split)".

## Setup and scope
- 22 classes as shipped, 150 images per class per zip. Which zip is training is **not confirmed by the paper** (publisher page returned 403; only Maracani's download config supports it). Primary direction: sup-0003 train, sup-0002 test (fixed before any score). The swapped direction is a declared sensitivity, and gives the same picture.
- Cleaning: 2 CRC-damaged members of sup-0002 dropped; all duplicate groups by bytes carry conflicting labels (3 in sup-0002, 6 in sup-0003, 4 images shared across zips) and were dropped by the protocol rules. Primary direction: train 3,284, test 3,292. 37 of 40 sample days occur in both zips, so image-level intervals are optimistic.
- Heads refitted on the training images, estimates only (the 15 IFCB estimates after the Feret swap), G1 off for the primary number, k = 4 residual primary, all hyperparameters frozen. Grayscale front end.

## Primary direction (train sup-0003, test sup-0002), 95% paired image bootstrap
| Model | macro-F1 | accuracy | balanced acc. | ECE | Brier |
|---|---|---|---|---|---|
| **LIB-R4 v2** (primary) | **0.887** [0.877, 0.897] | 0.888 [0.877, 0.898] | 0.888 | 0.011 | 0.166 |
| Image-only | **0.932** [0.923, 0.940] | 0.932 [0.923, 0.940] | 0.932 | 0.025 | 0.110 |
| LIB-R4 | 0.888 [0.877, 0.898] | 0.888 | 0.888 | 0.013 | 0.166 |
| LIB-D (no estimates) | 0.862 [0.851, 0.873] | 0.863 | 0.863 | 0.019 | 0.199 |
| V2 with G1 (3 WHOI22 pairs, descriptive) | 0.887 | 0.888 | 0.888 | 0.012 | 0.166 |
| V2, k = 0 (descriptive) | 0.870 [0.858, 0.881] | 0.871 | 0.870 | 0.019 | 0.190 |
| LIB-R4, k = 0 | 0.868 | 0.869 | 0.869 | 0.016 | 0.191 |
| LIB-D, k = 0 | 0.808 | 0.810 | 0.810 | 0.024 | 0.274 |

Paired differences (macro-F1; accuracy has the same sign and interval): V2 minus image-only **-0.045 [-0.055, -0.035]**; V2 minus LIB-R4 -0.001 [-0.007, +0.006]; G1 variant minus V2 0.000 (no change); LIB-R4 minus image-only -0.044; LIB-D minus image-only -0.069 [-0.081, -0.059]; V2 minus LIB-D +0.025 [+0.015, +0.035]; V2 k=0 minus V2 -0.017 [-0.025, -0.010] (the residual helps by 1.7 points here); V2 k=0 minus image-only -0.062. Weakest classes: `other_lt20` (V2 F1 0.720, image-only 0.795), `nanoflagellate` (0.752, 0.825), `pennate` (0.772, 0.862). Per-class F1/recall, Bray-Curtis and confusion matrices are in `metrics.json`.

## Swapped direction (train sup-0002, test sup-0003; sensitivity)
V2 0.888 [0.877, 0.898], image-only 0.935 [0.926, 0.942], LIB-R4 0.889, LIB-D 0.856; V2 minus image-only -0.047 [-0.059, -0.037]. Same sign, same size.

## Against the pre-registered criteria
- Roadmap target (V2 macro-F1 at least 0.91): **not met** (0.887, upper bound 0.897).
- Minimum claim (lower bound above 0.900 **and** accuracy above 0.88): **not met** on the first part (lower bound 0.877). Accuracy 0.888 clears 0.88 by a small margin (lower bound 0.877).
- Published context (indicative: different training set handling, grayscale, estimates for the named inputs, 6 images dropped): Sosik & Olson accuracy 0.88 is about equal to V2 (0.888); Zheng 2017 F 0.900 (definition not verified) lies above V2's interval; ViT ensemble 0.966 and EDeiT 0.995 are well above. Image-only (0.932) is above 0.900 and below 0.966.
- Kill rule: already holding after runs 110 and 111; this run does not change it. A glass-box model about 4.5 points under its own image-only head, with the pairs and the estimates adding nothing over LIB-R4, supports the wording "first glass-box IFCB classifier with cross-site evidence", with the loss against the image-only head stated.
- Calibration: V2 is better calibrated than image-only (ECE 0.011 against 0.025).

## Caveats
Image-level intervals are optimistic (shared sample days). The train/test label is unconfirmed (sensitivity gives the same result). Two damaged files in sup-0002 were dropped, so the exact published test list is not reproduced. Zheng's F definition unverified. Not Track B.
Integrity: proof script `hash ok 28 bad 0`, `compile ok`; run 108 `frozen.json` (12 files) matches after the run.

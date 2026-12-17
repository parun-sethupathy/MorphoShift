# Run 120: DAPlankton FlowCam one-shot pass, report (8 December 2026)

**What ran.** The pass declared in `117_phase_d_prep/PROTOCOL_DAPLANKTON_FINAL.md` (Design 2), copied into `AMENDMENT.md` with the date and time 8 December 2026, 01:09 IST. The scripts were copied byte-identical from run 117 (SHA-256 in `config.json`, block `prerun`). `--smoke-source` on 20 CytoSense fitting crops (CPU shim) passed first. Then `--full` ran once on the GPU, from 01:09:58 to 01:37:55 (1,677 s, exit 0). It computed features for the 11,209 CytoSense fitting crops, the 1,978 CytoSense early-stop crops and the 17,808 FlowCam reserve crops, in that order. It fitted V2, LIB_D, R4 and IMG on the CytoSense fitting crops only, then scored each model once. The first FlowCam feature chunk was written at 01:18:45, after the amendment. No out-of-memory error occurred and nothing was resumed. No label, split, weight or setting was changed. **The result is descriptive; the protocol sets no pass or fail.**

**Checks.** Before the pass, the proof script printed `hash ok 28 bad 0` and `compile ok`, and run 108 `frozen.json` checked 12/12 (`proof_before.txt`). The script's own frozen checks at start were 097 23/23 and 108 12/12. After the pass the same results held (`proof_after.txt`). The manifest SHA-256 matched (`94ab6477...`). No FlowCam crop failed to load (0 dropped), and no training file hash appears in the test set.

**Run notes.** During the EBM fits, joblib's loky `resource_tracker` printed three `KeyError` tracebacks about its temporary memmap files. This is a known Windows clean-up message from the worker pool; the fits finished, and every model reports its terms. The script rewrote `config.json` at its end, so the pre-run record (script, amendment, protocol and frozen-file hashes, seed, draws, workers, EBM `n_jobs`) was merged back under `prerun` after the pass. `make_tables.py` prints every table below from `metrics.json`; its output is `tables.md`. No number here was typed by hand.

## 1. Section 6 metrics, FlowCam reserve (n = 17,808)

Intervals come from the paired image bootstrap (2,000 draws, seed 42, draws shared across models). The group bootstrap of decision 10 is not run, because the data carry no culture or sample identifier. Each label is one cultured strain, so the images are not independent, and **every interval here is too narrow**.

| Model | Macro-F1 | 95% CI | Accuracy | 95% CI | Balanced acc. | ECE (15) | Brier | Bray-Curtis | EBM terms |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|
| V2 | 20.66 | [20.07, 21.21] | 21.38 | [20.79, 21.98] | 27.64 | 0.5872 | 1.3045 | 0.6659 | 53 |
| IMG | 22.78 | [22.22, 23.36] | 21.22 | [20.65, 21.82] | 31.77 | 0.7201 | 1.4747 | 0.6988 | - |
| R4 | 22.99 | [22.35, 23.57] | 22.28 | [21.68, 22.90] | 29.42 | 0.5511 | 1.2545 | 0.6488 | 53 |
| LIB_D | 27.10 | [26.47, 27.73] | 23.90 | [23.26, 24.51] | 33.07 | 0.5402 | 1.2162 | 0.6314 | 37 |

The library NaN rate on FlowCam is 0.0 and the noise-gated share is 0.0. The confusion matrices and the per-label precision are in `metrics.json`; every prediction is in `predictions.csv`.

### Per-label F1 and recall on FlowCam (F1 / recall, percent)

| Label | Support | V2 | IMG | R4 | LIB_D |
|---|---:|---:|---:|---:|---:|
| Aphanizomenon_flosaquae | 1138 | 32.5 / 20.6 | 24.2 / 13.8 | 42.4 / 28.8 | 20.5 / 11.6 |
| Apocalathium_malmogiense | 1647 | 66.4 / 74.9 | 38.5 / 24.3 | 73.2 / 85.1 | 57.4 / 55.2 |
| Chrysotila_roscoffensis | 453 | 0.0 / 0.0 | 9.1 / 44.8 | 0.0 / 0.0 | 0.0 / 0.0 |
| Diatoma_tenuis | 939 | 33.7 / 20.7 | 72.4 / 57.0 | 26.9 / 15.7 | 59.5 / 86.2 |
| Gymnodinium_corollarium | 2618 | 7.8 / 4.0 | 16.4 / 8.9 | 0.7 / 0.3 | 2.8 / 1.4 |
| Kryptoperidium_foliaceum | 1030 | 15.5 / 42.9 | 21.6 / 80.7 | 12.5 / 22.5 | 20.7 / 22.2 |
| Levanderina_fissa | 867 | 11.3 / 21.1 | 6.6 / 3.8 | 15.2 / 49.4 | 14.4 / 96.0 |
| Melosira_arctica | 826 | 56.1 / 92.0 | 58.9 / 48.7 | 55.0 / 82.3 | 61.4 / 67.0 |
| Nephroselmis_pyriformis | 286 | 69.1 / 52.8 | 23.0 / 79.0 | 74.3 / 59.1 | 79.8 / 68.2 |
| Peridiniella_catenata | 585 | 15.3 / 84.3 | 31.5 / 57.6 | 15.8 / 78.3 | 55.0 / 68.2 |
| Pseudopedinella_sp | 1849 | 0.0 / 0.0 | 0.9 / 0.5 | 0.0 / 0.0 | 0.0 / 0.0 |
| Rhinomonas_nottbecki | 1394 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 8.5 / 4.5 |
| Rhodomonas_salina | 2232 | 0.3 / 0.2 | 12.8 / 7.6 | 1.9 / 1.1 | 2.4 / 1.3 |
| Teleaulax_acuta | 486 | 1.8 / 1.0 | 25.7 / 49.8 | 27.0 / 18.7 | 24.2 / 14.4 |
| Tetraselmis_sp | 1458 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |

### Predicted label counts on FlowCam (column sums of the confusion matrix)

| Label | True | V2 | IMG | R4 | LIB_D |
|---|---:|---:|---:|---:|---:|
| Aphanizomenon_flosaquae | 1138 | 309 | 158 | 410 | 148 |
| Apocalathium_malmogiense | 1647 | 2070 | 437 | 2181 | 1519 |
| Chrysotila_roscoffensis | 453 | 3 | 4007 | 2 | 0 |
| Diatoma_tenuis | 939 | 214 | 540 | 156 | 1780 |
| Gymnodinium_corollarium | 2618 | 114 | 236 | 36 | 72 |
| Kryptoperidium_foliaceum | 1030 | 4658 | 6648 | 2677 | 1183 |
| Levanderina_fissa | 867 | 2359 | 129 | 4774 | 10687 |
| Melosira_arctica | 826 | 1884 | 538 | 1648 | 976 |
| Nephroselmis_pyriformis | 286 | 151 | 1683 | 169 | 203 |
| Peridiniella_catenata | 585 | 5842 | 1552 | 5229 | 865 |
| Pseudopedinella_sp | 1849 | 0 | 54 | 2 | 0 |
| Rhinomonas_nottbecki | 1394 | 0 | 1 | 1 | 69 |
| Rhodomonas_salina | 2232 | 133 | 410 | 336 | 214 |
| Teleaulax_acuta | 486 | 71 | 1394 | 187 | 92 |
| Tetraselmis_sp | 1458 | 0 | 21 | 0 | 0 |

Every model collapses most FlowCam crops onto a few labels:
- IMG: 6,648 crops go to *Kryptoperidinium* and 4,007 to *Chrysotila*.
- V2: 5,842 go to *Peridiniella* and 4,658 to *Kryptoperidinium*.
- R4: 5,229 go to *Peridiniella* and 4,774 to *Levanderina*.
- LIB_D: 10,687 go to *Levanderina*.

*Pseudopedinella*, *Tetraselmis*, *Rhinomonas* and *Rhodomonas* (6,933 crops together) are almost never recognised by any model (F1 at most 12.8, mostly near 0). The models agree on what transfers best: *Apocalathium*, *Melosira* and *Nephroselmis*, plus *Diatoma* for IMG and LIB_D.

## 2. Section 7 questions (no pass or fail)

| Paired difference (FlowCam) | Macro-F1 (points) | 95% CI (image bootstrap) | Accuracy (points) | Primary question |
|---|---:|---|---:|---|
| V2 minus IMG | -2.13 | [-2.86, -1.37] | +0.16 | yes |
| V2 minus LIB_D | -6.45 | [-7.14, -5.76] | -2.52 | yes |
| R4 minus IMG | +0.20 | [-0.59, +0.95] | +1.06 | no |
| LIB_D minus IMG | +4.32 | [+3.51, +5.09] | +2.68 | no |
| V2 minus R4 | -2.33 | [-2.80, -1.86] | -0.90 | no |

- **V2 minus IMG: -2.13 points of macro-F1 [-2.86, -1.37].** The named-measurement model with the frozen estimators does not keep up with the image-only head on macro-F1 across instruments. On accuracy the two are level (+0.16). After Phase C a loss was expected, and it is small next to the instrument gap below. Because the interval is too narrow, the sign is firmer than the size.
- **V2 minus LIB_D: -6.45 points [-7.14, -5.76].** On FlowCam, the estimator-free model is clearly better, so the Swin-estimated inputs cost transfer here instead of adding value. This fits the declared pixel-scale issue: the four estimated size inputs and `qc_log_major_px` are learned in IFCB pixels, and all DAPlankton crops were resized to 256 by 256. LIB_D has no pixel-unit column. LIB_D is also the best of the four models on FlowCam, with LIB_D minus IMG at +4.32 [+3.51, +5.09], and it has the best calibration and Bray-Curtis.
- **R4 minus IMG: +0.20 [-0.59, +0.95].** No difference is shown. **V2 minus R4: -2.33 [-2.80, -1.86].** The v2 change (the run 105 interaction limits and the FeretDiameter swap) costs about two points on FlowCam, although the two models are level on the CytoSense source (+0.08).
- **Transfer claim: none.** All four models reach 21 to 24% accuracy on 15 labels. This is far above chance (6.7%) but far below their CytoSense scores, and most labels are not recognised. Under the briefing's compatible-label requirement, no claim that the glass-box measurements transfer across instruments is supported by this pass.

## 3. CytoSense early-stop source check (n = 1,978)

| Model | Macro-F1 | 95% CI | Accuracy | 95% CI | Balanced acc. | ECE (15) | Brier | Bray-Curtis | EBM terms |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|
| V2 | 88.61 | [87.06, 89.88] | 88.78 | [87.26, 90.14] | 88.84 | 0.0183 | 0.1656 | 0.0283 | 53 |
| IMG | 97.00 | [96.25, 97.70] | 97.02 | [96.26, 97.72] | 97.05 | 0.0102 | 0.0434 | 0.0076 | - |
| R4 | 88.53 | [87.07, 89.78] | 88.68 | [87.21, 89.99] | 88.75 | 0.0215 | 0.1699 | 0.0228 | 53 |
| LIB_D | 80.69 | [78.94, 82.39] | 81.19 | [79.47, 82.86] | 81.10 | 0.0435 | 0.2663 | 0.0268 | 37 |

| Paired difference (CytoSense early stop) | Macro-F1 (points) | 95% CI | Accuracy (points) | Primary question |
|---|---:|---|---:|---|
| V2 minus IMG | -8.40 | [-9.99, -6.94] | -8.24 | yes |
| V2 minus LIB_D | +7.91 | [+6.19, +9.61] | +7.58 | yes |
| R4 minus IMG | -8.47 | [-10.07, -7.01] | -8.34 | no |
| LIB_D minus IMG | -16.31 | [-18.14, -14.48] | -15.82 | no |
| V2 minus R4 | +0.08 | [-0.88, +0.98] | +0.10 | no |

On the source instrument the order is reversed. IMG leads at 97.0, V2 and R4 are level at about 88.6, and LIB_D trails at 80.7. The fall from CytoSense to FlowCam in macro-F1 is 74.2 points for IMG, 68.0 for V2, 65.5 for R4 and 53.6 for LIB_D. Almost all of the FlowCam result is the instrument gap. The models that fit the source best lose the most, and the estimator-free model loses the least.

## 4. Published context, with caveats

Batrakhanov et al. 2024 (arXiv 2402.05615 v1, Table 3) report accuracy on the same LAB data, from 80/20 random splits with 5 repeats.
- CytoSense to FlowCam without adaptation: 19.0 (AlexNet) and 6.3 (ResNet-18).
- With Deep MEDA: 47.4 and 43.1.
- The no-adaptation averages over the six LAB pairs are 38.5 (AlexNet) and 28.9 (ResNet-18). The best LAB average is Deep MEDA, 67.0 (ResNet) or 64.7 (AlexNet).

The four models here reach 21.2 to 23.9% accuracy, in the same range as the published no-adaptation figures for this pair and far below the adaptation methods. This is not a like-for-like comparison:
- The adaptation methods use unlabelled FlowCam images, which this pass never does.
- The published backbones are trained end to end on CytoSense, while this pass uses a frozen Swin-T front end trained on IFCB data.
- The splits and repeats differ (one fixed manifest split here, five random splits there).
- The published metric is accuracy only. Macro-F1 is primary here.

## 5. Caveats

- Each label is one cultured strain per instrument, so a per-label result cannot separate morphology from culture appearance.
- The image bootstrap treats cultured images as independent, so the intervals are too narrow.
- The 15 estimated inputs carry IFCB feature names and were never validated on CytoSense or FlowCam, and the pixel-unit inputs mean different physical sizes on each instrument after the publisher's resize.
- FlowCam colour images were converted to grey by the front end.
- Phase F models were not scored here (decision 8).
- IFCB development crops were neither used nor scored.

## 6. Deviations from the protocol

None in data, labels, models, settings or order. Two procedural notes: the `config.json` pre-run block was merged back after the script overwrote the file (above), and the desktop session's request to keep the machine awake through the app's keep-awake tool was refused by the permission classifier. The pass ran as a background task, and its log shows no gap or interruption.

## Files

`AMENDMENT.md`, `config.json`, `proof_before.txt`, `proof_after.txt`, `full_stdout.txt`, `run_log.txt`, `metrics.json`, `predictions.csv`, `tables.md` (from `make_tables.py`), `smoke_source/`, `work/` (feature chunks). Scripts: `score_dap.py`, `front117.py`, `libworker117.py`, `cpu_shim117.py`.

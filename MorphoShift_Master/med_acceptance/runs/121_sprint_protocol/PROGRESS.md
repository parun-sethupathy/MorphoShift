# Run 121 metrics sprint: progress ledger

This file is a running summary of every arm, kept up to date as each one finishes. Each arm's full record is in its `REPORT_*.md`, `metrics_*.json` and the dated addendum in `AMENDMENT.md`. Paper writing is deferred (author's decision, 10 December 2026); this ledger and those files are the log.

## Evaluation

All scores are pooled out-of-fold results over the 55-day Med pool (36,983 crops), from day-grouped 5-fold cross-validation. Seed 42 is the primary fold assignment and seed 44 the replication.

The sealed reserved test is spent. Its published headline, LIB-R4 87.45 macro-F1, is not re-scored. CV numbers run higher than sealed-test numbers, because the 17 reserved days are harder.

## Arms

| Stage | Arm | Our model: seed-42 macro-F1 gain | Decision (our model) | Image heads | Commit |
|---|---|---|---|---|---|
| 2 | A1 measured inputs | A1a +0.43, A1b +0.37 | not adopted (rule 5: noise drop +6.3 / +9.5) | not applicable | `c8d10c8` |
| 3 | A2 outside crops | A2p −4.48, A2r −2.18 | not adopted | ±0.1, not adopted | `690eb75` |
| 4 | A3 texture and ring-wedge | +0.66 (CI 0.41 to 1.10) | not adopted (rule 5: noise drop +2.35) | not applicable | `8069f93` |
| 5 | A4 16 bags, 10 interactions | +0.2994 (CI 0.18 to 0.63) | not adopted (rule 1, 0.0006 short) | not applicable | `eaa608b` |
| 6 | A5 per-class offsets | **+0.5342** (CI 0.08 to 1.23); seed 44 +0.5940 | **adopted** | IMG090 +0.21, IMG092 +0.24; not adopted | `5115d8d` |
| 7 | A6 8-view averaging (over A0+A5) | +0.2749 (CI 0.00 to 0.69) | not adopted (rule 1) | IMG090 +0.68 (fails rule 5); **IMG092 +0.67, adopted** | `8bcfc1f` |
| 8 | A7 residual of 8 (over A0+A5) | +0.6704 (CI 0.36 to 1.18); noise drop −0.39 | not adopted (rule 6: residual share 11.07% > 10%) | not applicable | `254d3ee` |
| 9 | Exploratory stacks (Addendum I, never adopted) | S1 +1.72 (CI 1.37 to 2.51), S2 +1.47 (CI 1.12 to 2.14) over A0+A5; seed 42 only | measurement only; both exceed the residual budget (S1 10.98%, S2 12.62%); S1 noise drop 3.31 | gap to IMG092+A6: S1 2.27, S2 2.52 | `4db3a0e` |
| 10 | A8 budget-compliant stack A4+A6+A5, k=4 (Addendum J, over A0+A5) | **+0.6796** (CI 0.36 to 1.25); seed 44 **+0.5092** (CI 0.10 to 0.85); residual share 7.52% | **adopted** (selected after seeing results) | not applicable | `575a2e4` |
| 11 | A9 pair specialists over A8 (Addendum K) | −0.2026 (CI −0.45 to −0.01); fixes 267, breaks 360; residual share 8.67% | not adopted (rules 1, 3, 4; seed 44 not run, futility stop) | gap to IMG092+A6 3.31 to 3.51 | see git log |
| 12 | A10 per-day prior adaptation over A8 (Addendum L) | **+0.6703** (CI −0.21 to 1.53); seed 44 **+0.2606** (CI −0.45 to 1.07); fixes 761, breaks 562; residual share 7.52% | **adopted** (selected after seeing results; transductive within a day) | gap to IMG092+A6 3.31 to 2.64 | see git log |

## Adopted configuration so far (CV)

| Metric | A0 seed 42 | A0+A5 seed 42 | A0 seed 44 | A0+A5 seed 44 |
|---|---|---|---|---|
| Macro-F1 | 92.58 | 93.12 | 92.75 | 93.35 |
| Accuracy | 92.79 | 94.14 | 92.92 | 94.27 |
| Balanced accuracy | 94.57 | 93.36 | 94.74 | 93.65 |

A5 raises macro-F1 and accuracy, and lowers balanced accuracy. The offsets trade some rare-class recall for precision.

**Image head.** The best adopted image head is IMG092+A6, at 97.11 macro-F1 (seed 42). The CV gap from it to A0+A5 is 3.99 points. Before A6 it was 3.32 to IMG092 and 3.73 to IMG090.

## Not yet done

- Done: run 122 freeze, run 123 Utö check, run 124 decomposition (below). Stack seed 44 is optional (about 4.1 h). Then (refit v3 on all 55 days, `frozen.json`) and the leave-one-component-out ablation.
- A new held-out number for v3 needs a fresh labelled test set, which requires the author's approval to download and its own amendment.
- The Utö 2021 second-use check and the run 098 stress panel.


**Update 2026-12-11.** A8 adopted. Our model CV: seed 42 macro-F1 93.80, accuracy 94.82, balanced accuracy 93.88; seed 44 93.86 / 94.78 / 94.05. Against the sprint start (A0), that is +1.21 and +1.11 macro-F1. The gap to IMG092+A6 is 3.31 at seed 42.

**Run 122 freeze (2026-12-11).** v3 = A0+A4+A6+A5 and IMG092+A6 are frozen on all 36,983 pool crops.

- **Checks:** reproduction exact; 60 terms, all pairs allowed, 0 non-monotone curves; hashes recompute.
- **Ablation, macro-F1 contribution (seed 42):**
  - A5 +0.67 (CI 0.11 to 1.66);
  - A4 +0.40 (0.09 to 0.86);
  - A6 +0.08 (−0.30 to 0.58), so no demonstrated contribution and Addendum J's A6 condition is unmet; reported, and v3 is unchanged.
- **Still open:** no held-out number.

**Run 123, SYKE Utö 2021 (second use; cross-site, 4 mapped classes), 2026-12-11.** The sprint gains do not transfer.

| Model | Macro-F1 | Accuracy |
|---|---:|---:|
| v3 | 55.19 | 59.25 |
| v3 without offsets | 58.10 | 63.87 |
| LIB-R4 v2 | 58.18 | 61.60 |
| IMG092+A6 | 49.50 | 51.82 |
| IMG092 | 54.82 | 52.25 |

- v3 − LIB-R4 v2: −2.99 (CI −4.49 to −0.85).
- IMG092+A6 − IMG092: −5.31 (CI −6.47 to −2.94).
- Commit `20828e9`.

**Run 124, decomposition (post hoc, third use of Utö), macro-F1 change per step:**
- 55-day refit −1.57 (CI below 0);
- A4 +0.79 (CI above 0);
- A6 +0.70 (CI includes 0);
- A5 offsets −2.91 (CI below 0);
- image head refit −2.22 and A6 −3.09.

The Med-tuned offsets are the main cross-site cost. Commit `e636ed2`.

**Open decisions for the author:**
1. Whether to download SYKE-plankton_IFCB_2025 (Zenodo 10.5281/zenodo.17601020; 1.6 GB, CC BY 4.0, open) as the fresh test. It would be de-duplicated by image hash against the local SYKE 2022 and Utö 2021 files.
2. Whether to pre-register v3.1 = v3 without offsets (A0+A4+A6) for that test. It is the leading candidate from runs 123 and 124, but because it was suggested by Utö, it must be judged on new data.

MedPlanktonSet has only v1 on Zenodo, and it is fully local, so no fresh Med days exist.

## Update, 11 December 2026: run 125, fresh test on SYKE-plankton_IFCB_2025

The author approved the download, and both open decisions above are now closed. The archive MD5 matched the Zenodo record. The amendment (`9e7dc3c`) pre-registered the mapping, the overlap removal, v3.1 (labelled "selected after seeing results"), comparisons P1 to P5 and the decision rules before any image was decoded.

**The archive is mostly old data.**
- 12,751 of its 13,837 mapped images are byte copies: 12,294 of SYKE 2022 and 457 of Utö 2021.
- The fresh cohort is 1,083 crops in 79 bins: 989 from IFCB167 (2023 and 2024) and 94 from IFCB114. That instrument is new to this project.
- 3 classes are scored: Centric_diatoms 503, Chaetoceros_spp 327 and Cryptophyceae 241. Pyramimonas has only 10 crops.

| Model | Macro-F1 |
|---|---:|
| IMG092+A6 | 73.28 |
| IMG092 | 72.28 |
| v3 | 61.78 |
| v3.1 | 58.84 |
| LIB-R4 v2 | 58.14 |

Comparisons (bin bootstrap; the verdict needs the interval and the per-class sign rule):

| Comparison | Difference (95% interval) | Verdict |
|---|---|---|
| P1 v3.1 − LIB-R4 v2 | +0.71 (−0.73 to +2.73) | no difference shown |
| P2 v3.1 − v3 | −2.93 (−3.94 to −0.48) | inconclusive (Cryptophyceae moves the other way) |
| P3 v3 − LIB-R4 v2 | +3.64 (+1.25 to +5.44) | inconclusive (Cryptophyceae −2.33) |
| P4 IMG092+A6 − IMG092 | +0.99 (+0.03 to +5.47) | inconclusive (Cryptophyceae 0.00) |
| P5 v3.1 − IMG092 | −13.44 (−18.83 to −7.27) | non-inferiority not shown |

**Decisions, applied mechanically:**
- v3 stays the only sprint model, and v3.1 is a diagnostic.
- The sprint gain is not shown to transfer.

**Reading:**
- The Med offsets helped here and hurt on Utö 2021, so their cross-site effect depends on the site.
- The image heads' lead comes almost entirely from Centric_diatoms. With Centric dropped (S1), all models score 90.8 to 93.4.
- S2 (strict-fresh, 977 crops) gives the same picture. There, P3 is +4.78 (+3.57 to +6.49).

The desktop recomputed everything independently: cohort, scores, intervals and per-class differences all match.

## Update, 11 December 2026: arm A9, pair specialists

A9 added three binary EBM specialists to A8, one for each of the largest confusion pairs: curvisetus/Chaetoceros_spp, Leptocylindrus/Proboscia and Centric/Scrippsiella. A crop went to a specialist only when A8's top two classes were exactly that pair.

At seed 42, A9 scored 93.59 macro-F1 against A8's 93.80, a change of −0.20 (CI −0.45 to −0.01), with 267 fixes and 360 breaks. It fails rules 1, 3 and 4, so the futility stop applied and seed 44 was not run. The configuration stays A8 (v3).

The loss is all in the Chaetoceros pair, where errors rose from 704 to 826 and curvisetus F1 fell from 66.10 to 62.06. The other two pairs improved slightly: 222 to 219 and 132 to 106 errors. Inner-fold macro-F1 rose in every fold, but outer-fold macro-F1 fell in four of five. The desktop recomputed all numbers independently and they match; details are in `REPORT_A9.md`.

## Update, 11 December 2026: arm A10, per-day prior adaptation, adopted

A10 keeps A8's model unchanged and adds three steps:
1. calibrate A8's probabilities (one temperature and 15 class biases, fitted on inner folds);
2. re-estimate each test day's class mix from that day's unlabelled crops (EM prior correction, with a pull toward the training mix whose strength is chosen on inner folds);
3. refit the per-class offsets on the adapted inner scores.

It passes all six rules:
- seed 42: 93.80 to 94.47 (+0.67, CI −0.21 to 1.53), 761 fixes and 562 breaks;
- seed 44: 93.86 to 94.12 (+0.26, CI −0.45 to 1.07);
- the noise03 drop falls by 0.32;
- the residual share is unchanged at 7.52%.

Accuracy rises to 95.36 and balanced accuracy to 94.49 at seed 42. The gap to IMG092+A6 narrows from 3.31 to 2.64.

**Caveats:**
- **Batch requirement:** the method is transductive, so a day's crops must be classified as one batch.
- **Selection:** selected after seeing results.
- **Weak intervals:** both seed intervals include zero.
- **Fold losses:** one fold per seed loses more than 1 point.
- **Calibration:** ECE rises from 0.0044 to 0.0070.
- **Per class:** curvisetus loses 2.3 to 3.1 F1, while Proboscia, Leptocylindrus, Scrippsiella and Tenuicylindrus gain 1.7 to 3.1.

The desktop recomputed seed 42 with its own calibration and EM code. It got +0.63 (CI −0.23 to 1.45), and all rules still pass.

A v3.2 freeze (a frozen run like run 122) has not been done yet.

## Update, 11 December 2026: v3.2 frozen (run 126)

Run 126 freezes v3.2 = A10. It reuses the run 122 v3 model unchanged, referenced by hash, and stores the post-processing layer as plain JSON (`v3_2_postproc.json`). The layer has T 0.9644, α 200 and refitted offsets, all fitted on the seed-42 out-of-fold probabilities of all 36,983 crops. All four checks pass:
- the layer, fitted as one fold, reproduces A10's fold-0 predictions with 0 differences;
- run 122's hashes recompute, and v3's in-sample score through the stored bundle equals run 122's record;
- the JSON layer rescores exactly;
- all of run 126's own hashes recompute.

The CV numbers on record are those of A10. There is no held-out number.

## Update, 11 December 2026: run 127, final evidence (measurements only)

The amendment (`6226aa2`) was written before any number. No model changed. The desktop recomputed every headline number below.

**E1, daily class mix (55 days, out-of-fold).**
- **Counts against the image head:** v3.2's predicted counts give a mean daily L1 error of 0.068 (seed 42) and 0.112 (seed 44), against 0.058 and 0.044 for IMG092+A6. The declared non-inferiority margin of 0.02 is not met at either seed.
- **Daily tracking:** median per-class correlation of 0.999 for both models.
- **A10's day priors are not abundance estimates.** They are pulled toward the training mix: L1 0.69.
- **The image head gains from the same layer:** IMG092 + A10 layer 97.27, IMG092+A6 + A10 layer 97.53. The like-for-like gap is therefore 2.80 to 3.07 points, not 2.64.

**E2, random forests (day-grouped CV).**

| Model | Seed 42 macro-F1 | Seed 44 macro-F1 |
|---|---:|---:|
| RF on FeaturesV2 | 92.36 | 92.13 |
| RF on FeaturesV4 | 86.42 | 86.12 |
| RF on the base model's inputs (A0, no view averaging) | 91.87 | 91.86 |

- v3.2 − RF(V2): +2.11 (+0.92 to +3.35) at seed 42 and +1.99 (+0.96 to +3.46) at seed 44, so v3.2 beats the forest.
- A random split instead of day groups inflates the forest by +1.25 (+0.83 to +1.96).

**E3, across sites (test reused).**
- **Utö 2021:** v3.2 63.15 against v3 55.19, a gain of +7.96 (+6.40 to +9.36). This is likely optimistic, because the cohort's day batches were filtered by true label.
- **SYKE 2025:** v3.2 57.98 against v3 61.78, −3.80 (−5.21 to +2.88), so no difference is shown. Batches there have a median of 3 crops.

**E4, forward-in-time split.** Trained on 32 days and tested on the 23 later days. Labelled "pool reused": the test days were used in earlier design choices.

| Model | Macro-F1 | Accuracy |
|---|---:|---:|
| v3 | 89.61 | 92.92 |
| v3.2 | 91.58 | 95.11 |
| IMG092+A6 | 94.24 | 96.06 |
| IMG092+A6 + A10 layer | 95.92 | 97.53 |
| RF on FeaturesV2 | 87.60 | 90.32 |

- v3.2 − v3: +1.97 (+0.31 to +3.38).
- v3.2 − IMG092+A6: −2.66 (−4.39 to −1.80).
- v3.2 − RF: +3.98 (+1.12 to +7.29).
- Daily class-mix L1: v3.2 0.141, v3 0.204, IMG092+A6 0.226.

**Commits:** `bb42974`, `7124f4e`, `b6dc4ee`.

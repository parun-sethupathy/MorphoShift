# WHOI independent confirmation

**Decision. The frozen model remains the reference. Both confirmation gates missed.** The Red Sea gain from noise training did not repeat at the required magnitude, and the primary eccentricity edit remained uncertain on the released images.

The checksum-locked cohort includes 500 crops for each of five shared groups, 542 acquisition dates and 11 IFCB identifiers. All 2,500 decoded. One lacked usable extractor measurements, leaving 2,499 edit pairs. The archive was acquired by the WHOI IFCB Lab on Northeast U.S. Shelf cruises. The audit excluded two overlapping source IDs from the source inventory, checked the selected crops for exact pixel duplicates, and selected by acquisition day before any predictions. The class head retained all its outcomes and counted predictions outside the five groups as errors. The balanced sample estimates performance on this evaluation slice. [Dataset and license](https://huggingface.co/datasets/sosiklab/NES-plankton-IFCB-classifier-2022-dataset) · [Design](DESIGN.md) · [Cohort](cohort.json)

| Image condition | Clean-trained macro-F1 | Noise-trained macro-F1 | Gain and paired 95% interval | Noise-trained accuracy | Noise-trained predictions outside slice |
|---|---:|---:|---:|---:|---:|
| Released | 50.09% | 50.73% | +0.64 points (−0.62 to +1.92) | 38.68% | 47.12% |
| Added Gaussian noise | 49.18% | 49.61% | +0.43 points (−1.09 to +1.93) | 40.76% | 36.24% |

The noisy gain fell below 0.50 points. Average normalized error across six measurements was 0.3811 for the clean-trained model and 0.3815 for the noise-trained model on the noisy copies. On released images the noise-trained model's recall ranged from 26% for *Leptocylindrus* to 47% for *Pyramimonas*. The largest out-of-slice predictions were `Tenuicylindrus_belgicus` (444) and `Asterionellopsis_cf._glacialis` (359). [Metrics](metrics.json) · [Released predictions](clean_predictions.csv)

| Eccentricity edit | Macro-F1 before → after | Fixed / broken | F1 change and paired 95% interval |
|---|---:|---:|---:|
| Released, clean-trained | 50.10% → 51.11% | 57 / 39 | +1.01 points (+0.14 to +1.88) |
| Released, noise-trained, primary | 50.74% → 51.35% | 54 / 40 | +0.61 points (−0.14 to +1.35) |
| Added noise, clean-trained | 49.15% → 50.29% | 76 / 49 | +1.14 points (+0.22 to +2.10) |
| Added noise, noise-trained | 49.58% → 51.84% | 90 / 34 | +2.26 points (+1.31 to +3.17) |

For the primary edit the net fix rate was +0.56 points, with a paired interval of −0.16 to +1.28. The noisy secondary result was stronger on both metrics, with a net fix interval of +1.37 to +3.13 points. The paired noisy images received the algorithmic eccentricity from their corresponding released crops. Evaluation covers a new IFCB collection and simulated noise, with no physical paired exposures. [Paired predictions](noise03_predictions.csv) · [Reference measurements](measurements.csv)

The initial runner hit a read-only array when converting measurement units and later a variable-name collision at the transition to the noisy condition. Both fixes reused the frozen cohort and reference files. The clean scores reproduced after restart. Recomputed all eight main and edit scores and verified counts, cohort order, source hashes and frozen checkpoints. Med reserved and DA FlowCam remain sealed.

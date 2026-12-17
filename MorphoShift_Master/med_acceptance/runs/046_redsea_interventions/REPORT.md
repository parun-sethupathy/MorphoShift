# MorphoShift Red Sea concept replacement audit

**Decision. Joint replacement showed a favorable point estimate on the primary comparison, with uncertain benefit.** Eccentricity was the most consistent lead for a follow-up. The audit supports keeping the noise-trained variant as a transfer candidate. An automatic replacement policy still needs validation.

## What changed

Both models were frozen. We replayed run 045 on 3,111 Northern Red Sea images from 176 acquisition days and reproduced every original class prediction. We then replaced six concept inputs with the published values while keeping the other 17 inputs and the EBM fixed. The six were area, eccentricity, solidity, blob count, minor axis length and extent. All 3,111 images had usable measurements for all six. The noisy copies received the measurements of their corresponding released images. There was no model fitting or external threshold selection. [Protocol](DESIGN.md) · [Data](https://zenodo.org/records/20716677)

## Replacing all six measurements

| Images | Model | Macro-F1 before → after | Change in points (paired 95% interval) | Fixed | Broken | Net |
|---|---|---:|---:|---:|---:|---:|
| Released | Clean-trained | 73.97% → 76.49% | +2.51 (−0.01 to +6.57) | 193 | 200 | −7 |
| Released | Noise-trained, primary | 77.32% → 79.40% | +2.08 (−0.55 to +5.66) | 195 | 189 | +6 |
| Added noise | Clean-trained | 67.09% → 75.37% | +8.28 (+4.24 to +14.66) | 267 | 195 | +72 |
| Added noise | Noise-trained | 71.10% → 76.79% | +5.69 (+2.35 to +10.68) | 255 | 190 | +65 |

On the released images, the noise-trained model's accuracy moved from 80.55% to 80.75%. Its net accuracy gain was +0.19 points, with a paired 95% interval from −2.82 to +3.93 points. On the noisy copies, both models had positive macro-F1 intervals, while both net accuracy intervals still spanned zero. Intervals resample acquisition days, preserving the pairing between unedited and edited predictions.

Macro-F1 gives equal weight to the five label groups. In the primary comparison, recall rose from 66.25% to 85.00% for *Thalassionema* and from 61.54% to 76.92% for *Proboscia/Rhizosolenia*, while *Leptocylindrus* fell from 70.40% to 64.34%. The two improving groups contained 80 and 52 images, respectively. In the same comparison, 58 images changed from one wrong answer to another.

## Which individual measurements mattered

| Single replacement, noise-trained model | Released fixed / broken | Released F1 gain | Added-noise fixed / broken | Added-noise F1 gain |
|---|---:|---:|---:|---:|
| Area | 13 / 22 | +0.35 points | 20 / 11 | +1.81 points |
| Eccentricity | **132 / 43** | +1.02 points | **165 / 30** | +1.85 points |
| Solidity | 43 / 75 | −0.32 points | 52 / 47 | +0.60 points |
| Blob count | 6 / 7 | −0.42 points | 3 / 6 | +0.09 points |
| Minor axis length | 65 / 58 | +1.44 points | 78 / 56 | +1.46 points |
| Extent | 24 / 52 | +0.11 points | 26 / 46 | +0.13 points |

Eccentricity also fixed more than it broke in both clean-trained comparisons. On released images, it gave the largest net number of fixes for the noise-trained model, while minor axis length gave the largest single-swap macro-F1 gain. Single swaps are exploratory, and their effects cannot be added together. They can create combinations of measured and predicted features that would differ from jointly measured values.

## Limits and verification

The replacement values came from Red Sea Python V4 feature extraction, while the model learned from Med MATLAB V2/V4 features. The formulas correspond, but segmentation differences can change their values. These are substitutions using an independent measurement workflow, so the results do not establish biological ground truth, performance on the full 15-class task or robustness to a second physical exposure. [Python IFCB features](https://github.com/WHOIGit/ifcb-features/blob/main/FEATURES.md) · [MATLAB IFCB features](https://github.com/hsosik/ifcb-analysis/wiki/feature-file-documentation)

Recomputed F1 and fix/break counts for all 28 comparisons from the saved paired decisions. Verified exact replay of the original decisions, manifest alignment and frozen input hashes. Med's reserved test and DA FlowCam remain sealed. [Metrics](metrics.json) · [Released paired predictions](clean_paired.csv) · [Added-noise paired predictions](noise03_paired.csv)

The next bounded comparison is a prespecified eccentricity-only check on separate acquisition data with compatible measurements. Keep the unedited noise-trained model as the reference and require a positive paired improvement in both macro-F1 and net fixes before promoting a replacement policy.

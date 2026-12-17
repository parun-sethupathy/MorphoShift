# MorphoShift external transfer pilot

**Decision. The noise-trained variant passed the predeclared external pilot gate.** Advance it as a candidate for confirmation alongside the clean-trained reference. This five-group experiment does not establish performance on the full 15-class task.

## Experiment

Run 045 compared the frozen clean-trained and noise-trained predictors from run 044. Each averaged three seeds and used the same source-fitted 23-concept Explainable Boosting Machine (EBM) and fixed preprocessing rule. External labels were used for evaluation only. The two conditions were released camera images and paired copies with Gaussian noise at a standard deviation of 0.03 on a 0–1 intensity scale. The fixed local filter flagged 0% of released images and 100% of the noisy copies for both predictors. [Protocol](DESIGN.md)

The Northern Red Sea IFCB133 data contributed 3,111 images, 512 acquisition bins and 176 days. All three downloaded files passed the publisher’s checksum. Every selected PNG decoded and matched exactly one feature row. The audit found zero overlapping ROI identifiers with the Med manifest. The original Red Sea data are licensed CC BY 4.0. [Dataset and license](https://zenodo.org/records/20716677) · [Audit](audit.json)

The five shared groups were *Chaetoceros* (1,379), *Pyramimonas* (1,171), *Leptocylindrus* (429), *Thalassionema* (80) and combined *Proboscia/Rhizosolenia* (52). We summed the probabilities of the two Med *Chaetoceros* outcomes and excluded Red Sea cyst, single-cell and mixed labels from that evaluation group. Predictions outside the five mapped groups counted as errors.

## Results

| Red Sea condition | Macro-F1, clean → noise-trained | Gain, percentage points (paired 95% interval) | Accuracy, clean → noise-trained | Six-concept normalized MAE, clean → noise-trained |
|---|---:|---:|---:|---:|
| Released images | 0.7397 → **0.7732** | +3.34 (+0.77 to +5.97) | 79.52% → 80.55% | **0.3013** → 0.3041 |
| Added Gaussian noise | 0.6709 → **0.7110** | +4.01 (+1.56 to +6.44) | 79.46% → 78.11% | 0.3283 → **0.3088** |

Intervals use 2,000 paired bootstrap draws of acquisition days. Concept error is averaged over six measurements, scaled by their Med training interquartile ranges after the existing transformations. Each measurement had 3,111 usable pairs. The six are area, eccentricity, solidity, extent, minor-axis length and blob count. The external Python workflow and Med MATLAB workflow can produce different segmentation, which affects agreement. [Python IFCB feature definitions](https://github.com/WHOIGit/ifcb-features/blob/main/FEATURES.md) · [MATLAB IFCB feature definitions](https://github.com/hsosik/ifcb-analysis/wiki/feature-file-documentation)

| Label group | Released recall, clean → noise-trained | Added-noise recall, clean → noise-trained |
|---|---:|---:|
| *Chaetoceros* | 84.70% → 85.86% | 86.29% → 88.54% |
| *Pyramimonas* | 78.91% → 79.85% | 78.99% → 73.27% |
| *Leptocylindrus* | 70.86% → 70.40% | 71.79% → 65.97% |
| *Thalassionema* | 66.25% → 66.25% | 45.00% → 57.50% |
| *Proboscia/Rhizosolenia* | 48.08% → 61.54% | 25.00% → 42.31% |

The noisy macro-F1 gain exceeded the required 0.005, noisy concept error fell, and released-image macro-F1 rose. The noisy condition shows a trade-off. Recall improved for the two smallest groups, while recall fell for *Pyramimonas* and *Leptocylindrus* and overall accuracy dropped 1.35 percentage points. Released-image concept agreement was slightly worse for all six measurements even as classification improved.

This supports transfer to one independently acquired IFCB collection. The taxonomy covers five shared groups, the instruments use the same IFCB technology, and the paired perturbation is simulated. The earlier 15-class Med development score measures a different task. The experiment did not establish that externally measured concept replacements improve decisions.

## Verification and next decision

Recomputed macro-F1 and accuracy from the two saved prediction files and matched the recorded values. Verified manifest alignment, unique image IDs and the absence of shared ROI identifiers with Med. Med’s reserved test and DA FlowCam remain sealed. [Metrics](metrics.json) · [Released predictions](clean_predictions.csv) · [Added-noise predictions](noise03_predictions.csv)

The next check is a fixed comparison of concept replacements on the six compatible measurements, with corrections and breakages reported separately. That check should determine whether the stronger classification also yields useful corrections, given the slight drop in released-image concept agreement.

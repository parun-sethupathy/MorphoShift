# Stint 1 · Paired-mixture EBM results

**Decision. Retain the frozen run 044 EBM.** The paired-mixture head passed three of its four primary checks. It produced 11 net fixes after replacing eccentricity on clean images. The matched measured-only head produced 14. The paired head also lost more than 0.5 macro-F1 points after replacing all 16 estimated measurements in each condition.

## Matched comparison

This source screen used 16,852 Med fitting images and 7,790 scoring images from nine disjoint station-days. Run 044 predictions replayed exactly across clean, simulated Gaussian noise and contrast plus blur. Each fitting image received 16 estimates from a three-seed ensemble fitted on other station-days. The four refits shared 23 inputs, the frozen head's three interaction pairs, the same inverse-frequency class weights and the same total weight per original image. The mixture and shuffled-residual arms each used five variants per image. Unedited and edited scoring vectors were identical across heads. [Configuration](config.json) · [Fold manifest](fold_manifest.csv)

| EBM | Clean unedited macro-F1 | Clean with eccentricity replaced | Clean fixes / breaks | Noise unedited macro-F1 | Contrast plus blur unedited macro-F1 |
|---|---:|---:|---:|---:|---:|
| Frozen run 044 | **86.50%** | 86.39% | 55 / 51 | **83.01%** | 84.68% |
| Measured-only refit | 86.19% | 86.56% | 61 / 47 | 82.78% | 84.80% |
| Predicted-only refit | 85.63% | 85.62% | 44 / 33 | 81.90% | 84.43% |
| Paired mixtures | 86.42% | 86.56% | 43 / 32 | 82.17% | **84.83%** |
| Shuffled-residual mixtures | 85.37% | 85.56% | 45 / 36 | 81.53% | 83.70% |

The paired head lost 0.09 points of unedited clean macro-F1 against the frozen reference, within the 0.50-point tolerance. Eccentricity replacement added 0.15 points for the paired head, with a paired 95% station-day interval of −0.99 to +0.77 points. The paired head broke fewer correct decisions than the measured-only refit and repaired fewer prior errors.

The clean paired edit curve for budgets 0, 1, 3, 6 and 16 was **86.42%, 86.56%, 86.56%, 86.62% and 83.36%**. Relative to its own unedited score, the 16-value replacement dropped 3.06 points on clean, 0.83 under simulated noise, and 3.35 under contrast plus blur. No unedited gain approached the 1-point target.

## Verification and scope

Verified all 75 reported scores and fix, break and wrong-to-wrong counts from the prediction CSVs. Checked source hashes, station-day fold isolation, exact frozen replay and exact reconstruction of EBM scores from individual terms. All models received identical concept estimates at each edit budget, so concept error is shared by design. The clean primary edit's per-image class scores and term deltas are saved separately. The comparisons use previously inspected Med source days and simulated shifts. [Metrics](metrics.json) · [Clean predictions](clean_predictions.csv) · [Noise predictions](noise03_predictions.csv) · [Contrast plus blur predictions](contrast_blur_predictions.csv) · [Edit terms](primary_edit_terms.npz)

Med reserved, DA FlowCam and Red Sea stayed outside this run. Stint 2 is the measurement-workflow audit. It begins after user permission. [Resume notes](../../../../read_me_master_context.md#historical-context-archive)

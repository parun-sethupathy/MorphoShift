# MorphoShift continuation results

**Lead model:** frozen mid-layer Swin-Tiny, three concept predictors averaged before classification, an eccentricity specialist, three direct grid measurements, and the fixed additive EBM. All class scores pass through 19 named values. On the full MedPlanktonSet development split, it scored **0.8814 macro-F1** and **88.09% accuracy**. This configuration is a provisional inference model.

## Experiments and results

| Question | Result |
|---|---|
| Do fine crops help? | Local concept error fell 34% against coarse crops. Macro-F1 fell from 0.8180 to 0.8106 on the 1,000-image pilot. The source-selected MLP with direct local measurements scored 0.8318. |
| Does adaptive routing save time? | The router halved fine crop reads. Median latency rose from 75.6 ms to 77.3 ms, and local measurement error was worse than with random or contrast selection at the same crop budget. |
| Do quick changes to the pilot's global predictor help? | Native dimensions and affine calibration failed the source-only promotion rule. |
| Does more source data help? | On the 9,598-image development split, training the same concept predictor with 27,385 images raised mean macro-F1 from 0.8089 to 0.8585 versus its 4,000-image control. The paired station-day gain interval was 0.0393 to 0.0684. |
| Does a wider concept head help? | The wider head cut mean source validation error from 0.2935 to 0.2654. Full development macro-F1 rose to 0.8715 across three seeds. The paired gain interval was 0.0041 to 0.0325. |
| Does a different backbone help? | Full-layer Swin, CLIP, and Swin/CLIP fusion missed the source validation improvement threshold. The mid-layer Swin representation stayed. |
| Does averaging concepts help? | Averaging the three wider predictions and adding the source-qualified eccentricity specialist reached **0.8814**. Its paired gain interval against the mean of individual wider seeds was 0.0082 to 0.0166. The half-turn specialist failed its source threshold. |
| Does a different EBM help? | Noise augmentation failed the source criteria. A 600-round cap and lighter class weights gave training-fold gains of 0.0036 and 0.0040, below the preset 0.005. The original 400-round EBM stayed. |
| Do four extra contrast symmetry measurements help? | The measured-input score improved from 0.8792 to 0.8871. Automatic classification improved from 0.8814 to 0.8833, below the 0.005 promotion rule. The 23-concept ablation remains separate. |
| Do confidence scaling or rotated views help? | Temperature scaling reduced development calibration error but worsened log loss. Averaging a half-turn improved source concept error by about 1%, below the 3% rule, while averaging four views made it worse. Neither changed the lead model. |
| Do coarser numeric concepts help corrections? | Eight or sixteen source quantile bins reduced the net harm of replacement. Both still broke more decisions than they fixed, so both stopped on source validation. |
| Does a separate Chaetoceros decision help the weakest class? | The grouped head reduced source-validation macro-F1 from 0.8467 to 0.8383 and subgroup recall from 0.447 to 0.421. It did not qualify for development. |

## Reliability and remaining limits

- The full-split image-only reference scored 0.9674, leaving an **8.60 percentage point** macro-F1 gap. The point estimate meets the 10-point target. A paired bootstrap over 13 development station-days gave a 95% gap interval of 6.89 to 14.24 points. Chaetoceros curvisetus/pseudocurvisetus remained the weakest class (F1 0.491).
- Replacing all 16 predicted values with the published measurements fixed **401** decisions and broke **440**. Macro-F1 after full replacement was 0.8792. A separate audit of the individual wider seeds found that replacing half-turn asymmetry or eccentricity alone could help. This audit suggested the specialist experiment, and the promotion rule for that experiment used source validation. The fixed edit rule did not qualify on source data.
- The disagreement-based edit test fixed 24 and broke 12 decisions at its larger request budget on held-out source folds. The F1 gain was 0.0016 for 1,739 simulated requests, below the preset threshold. It did not advance to development.
- On 480 paired development images, clean live replay matched cached labels exactly. Synthetic brightness changes had little effect. Noise reduced macro-F1 from 0.8894 to 0.8551 and blur reduced it to 0.8747. A filter chosen from training images reduced noisy local error from 0.2142 to 0.1444 and recovered noisy macro-F1 to **0.8830**. The clean score was unchanged on this sample. Actual acquisition differences need their own evaluation.
- With the same frozen filter at Gaussian noise SD 0.03 and 0.04, macro-F1 improved from 0.8093 to 0.8339 and from 0.7341 to 0.7810, respectively. At SD 0.01, classification improved slightly but local measurement error increased. This is why the filter remains optional.
- Med development has informed multiple experiments. Med reserved and DA FlowCam remained sealed. These runs give within-Med development evidence. They do not establish cross-microscope performance or validated human interventions.

## Reproduction and next decision

The raw-image CLI in this folder shows class scores, the additive contributions for all 19 inputs, the three local measurements by tile, and the output after one user edit. The example was replayed against a saved prediction. Removing a duplicate grid calculation reduced median runtime from 47.1 to 42.2 ms on 48 paired images with identical output. The optional local noise filter is separate from the clean configuration. `model_manifest.json` pins the inference artifacts by SHA-256.

Keep the 19-concept pipeline as the development lead and the 23-concept expansion as an ablation. Before a paper lock, the next experiment should predeclare how to test corrections on independent data and how to judge robustness across acquisition settings. More scores on the same Med development split would answer those questions poorly.

# MorphoShift adaptive CBM pilot results

**Selected development candidate:** 23 named concepts with a three-interaction EBM. It cleared both frozen point estimates on the same 9,598 Med development images. The 19-concept production-style demo and all previous artifacts remain intact.

## Source screening

All results below use the same 7,790 source validation images from nine held-out station-days. Base projections and measured class heads were fit on 19,595 other source images. Gates and residuals were fit in group cross-fitting folds. Candidate ordering, guards and final scoring rules were fixed in `DESIGN.md` before fitting.

| Candidate | Macro-F1 | Accuracy | Decision |
|---|---:|---:|---|
| Frozen recipe replay | 0.8467 | 0.9146 | Baseline |
| Static concept blend | 0.8518 | 0.9155 | Qualified |
| Adaptive concept gate | 0.8496 | 0.9159 | Trailed static control |
| Concept correction cascade | 0.8536 | 0.9167 | Qualified |
| Matched 23-concept additive EBM | 0.8618 | 0.9196 | Qualified |
| 23-concept EBM with three interactions | **0.8659** | **0.9221** | Selected |

The static blend and adaptive gate used the same visual and geometry specialists. The gate moved each weight according to predicted measurement error. The cascade learned bounded concept residuals from named values only. The 23-input heads used identical measurements and training rows. Every taxonomy head received only named values.

## Frozen development comparison

| Metric | 19 concepts, additive | 23 concepts, three interactions |
|---|---:|---:|
| Macro-F1 | 0.8814 | **0.8856** |
| Accuracy | 88.09% | **88.65%** |
| Macro-F1 with the 16 estimates replaced by measurements | 0.8792 | **0.8881** |
| Repaired / broken after replacement | 401 / 440 | 390 / 407 |
| Breakage among initially correct predictions | 5.20% | **4.78%** |

Macro-F1 gained 0.00417. The paired station-day 95% interval was **−0.0020 to +0.0117**. Against the previously scored matched 23-concept additive head (0.8833), the candidate gained 0.00233 in a post hoc comparison, with an interval of −0.0009 to +0.0087. Both intervals span zero. The score clears the development promotion rule, and a repeat on independent data is still needed. Replacements improved the candidate's macro-F1 but broke 17 more decisions than they repaired overall.

The three pairs all involve local repetition strength. They pair it with extent, average texture contrast and estimated biovolume. `interaction_terms.npz` stores each term, intercept and class order. The native Interpret global visualization omits multiclass pair terms. The separate export reconstructs every development logit and reproduces every saved candidate label. A raw image replay also matched its cached label and showed 23 inputs and 26 score terms.

## Review and recovery

Adversarial plan review passed after adding the matched 23-value control and replacing the incompatible net-repair gate with a breakage-rate guard. Code review led to exact baseline replay by ROI, correct full-source clipping limits and a separate interaction term export. A NumPy Boolean prevented the original final JSON write after the model and predictions were saved. `finalize.py` recovered the report from the frozen outputs without refitting or selecting another candidate. The classifier's term sum, prediction match, and held-out ROI order were verified independently.

Med reserved and DA FlowCam stayed sealed. For CONDA, the next separate experiment should define target calibration batches and later scoring batches before adaptation. The current gate operates per image and the selected model uses a fixed EBM. [Primary-source notes](RESEARCH.md)

## Local inference

From the project workspace, run the candidate on a local image with the existing RTX 4050 environment:

```powershell
& 'MorphoShift_Master/prelock/.venv/Scripts/python.exe' 'MorphoShift_Master/med_acceptance/runs/042_adaptive_cbm/predict.py' 'C:\path\to\plankton.png'
```

The output reports the predicted class, the 23 values in model units and the exact score contribution of each term. `example_prediction.json` is a verified sample output.

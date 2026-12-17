# Additive and interaction heads on mixed labels

The additive EBM scored **78.05% macro-F1** on later WHOI, **1.76 points above** the matched linear head. The paired interval was **−0.57 to +4.18 points**. That missed the positive lower-bound criterion. Red Sea stayed roughly flat. SMHI dropped 0.62 points. The preselected three interaction terms gave no clear gain over the additive model and lost 1.65 points on SMHI versus the linear model.

| Cohort | Linear | Additive EBM | EBM with three pairs |
|---|---:|---:|---:|
| Later WHOI | 76.29% | 78.05% | 77.60% |
| Red Sea | 82.32% | 82.24% | 82.27% |
| SMHI | 89.48% | 88.85% | 87.83% |

Red Sea eccentricity edits with the additive EBM fixed **33** and broke **19** decisions, gaining **1.46 points**. On WHOI they fixed and broke **18** each and lost **0.23 points**. The intervention still depends on the cohort. The code reproduced every linear seed prediction and reconstructed EBM logits from all terms and the intercept. InterpretML's bundled global plots omit multiclass pairs, so any future explanation using pairs needs to display these terms explicitly. Keep run 044 as the frozen reference. [Metrics](metrics.json)

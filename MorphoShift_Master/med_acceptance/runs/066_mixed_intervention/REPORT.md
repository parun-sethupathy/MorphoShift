# Eccentricity edit after mixed calibration

Replacing estimated eccentricity alone did not help the mixed head. It lost **0.26 macro-F1 points on later WHOI** and **0.38 on Red Sea**. More decisions broke than improved on both cohorts. All 953 WHOI and 3,111 Red Sea crops had usable values. The five unedited runs per arm reproduced their saved decisions exactly.

| Cohort | Fitting data | F1 change in points | Paired 95% interval | Fixed / broken |
|---|---|---:|---:|---:|
| Later WHOI | Med | +0.01 | −1.28 to +1.21 | 16 / 13 |
| Later WHOI | WHOI | −2.81 | −4.25 to −1.33 | 16 / 49 |
| Later WHOI | Mixed | −0.26 | −1.17 to +0.61 | 12 / 16 |
| Red Sea | Med | −0.22 | −0.83 to +0.32 | 6 / 13 |
| Red Sea | WHOI | −3.86 | −5.61 to −2.18 | 18 / 194 |
| Red Sea | Mixed | −0.38 | −0.91 to +0.18 | 4 / 18 |

The edit uses values from a documented measurement workflow. This evaluates whether supplying that value helps the model on these cohorts. It does not establish the biological accuracy of the reference. The same edit previously helped the original frozen EBM on Red Sea. The effect depends on the fitted head and cannot be carried over to a new head by assumption. [Run 046](../046_redsea_interventions/REPORT.md) · [Design](DESIGN.md) · [Metrics](metrics.json)

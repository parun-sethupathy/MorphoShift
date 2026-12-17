# WHOI chronological calibration

Local calibration helped later WHOI images when all belonged to the five known groups. The fixed cutoff was September 22, 2012, chosen from the calendar alone. Scoring used 953 crops after the cutoff. Each fit used one crop from a distinct earlier date per label. Five seeds sampled labels independently, then voted. As a result, the vote used more unique labels than one fit.

| Features | Med head | 25 labels per group, mean single fit | 25 labels per group, vote | 100 labels per group, vote |
|---|---:|---:|---:|---:|
| 23 concepts | 68.05% | 71.26% | 73.74% | 77.36% |
| Image embedding | 70.14% | 82.09% | 86.48% | 91.26% |

At 25 labels per group per fit, the vote gained 5.68 points with concepts (paired date interval +2.28 to +8.87) and 16.34 with images (+12.78 to +19.93). This is a chronological replay of an audited collection. Unknown-group acceptance and cross-collection transfer remain separate problems. [Metrics](metrics.json) · [Label selections](fit_labels.csv)

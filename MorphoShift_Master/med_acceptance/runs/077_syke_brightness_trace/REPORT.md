# Does the Finnish gain survive an exposure change?

Mixed training retained the Finnish concept advantage under both synthetic exposures, with gains of **2.91** and **3.37 macro-F1 points**. The paired acquisition-day 95% intervals were **+0.66 to +5.15** and **+1.31 to +5.51**, respectively. These affine intensity changes preserved the pixel grid and left both groups unchanged. They provide a paired sensitivity test on the inspected Finnish cohort. [Metrics](metrics.json) · [Design](DESIGN.md)

| Input | Med-only concepts | Mixed concepts | Med-only images | Mixed images |
|---|---:|---:|---:|---:|
| Released crops | 91.24% | 94.56% | 95.50% | 97.63% |
| Darker | 91.41% | 94.33% | 94.88% | 97.47% |
| Brighter | 91.18% | 94.56% | 96.01% | 97.52% |

Restoring just the original estimated gray-level value added **0.29 points** under darkening and **0.23** under brightening to the mixed concept head. That fixed 3 and broke 0 decisions in the dark condition and fixed 3 and broke 1 in the bright condition. Both paired intervals included zero. The score-term evidence from run 074 and this exposure manipulation answer different questions. The latter leaves other lighting shifts, microscope changes and shape-preserving acquisition effects open. [Original model trace](../074_syke_confirmation/head_trace.json)

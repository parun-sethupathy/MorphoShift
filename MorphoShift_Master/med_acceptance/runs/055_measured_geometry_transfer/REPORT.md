# Measured geometry transfer

Measured size and blob count helped across collections. Both source-trained classifier recipes gained upon adding area, minor-axis length and blob count to eccentricity, solidity and extent. These heads use archived or recomputed measurements directly. They test the information in those inputs under a head fitted to them.

| Five-group cohort | Shape, linear | Six measurements, linear | Shape, quadratic | Six measurements, quadratic | Frozen CBM |
|---|---:|---:|---:|---:|---:|
| Med source scoring | 68.67% | 81.03% | 67.87% | 83.55% | 88.41% |
| WHOI | 39.00% | 48.15% | 37.96% | 45.04% | 50.74% |
| Red Sea | 58.51% | 63.20% | 60.89% | 66.90% | 77.32% |

On WHOI, the linear gain was 9.15 macro-F1 points (paired date interval +7.37 to +10.86). All four external intervals for adding size and count excluded zero. The added inputs include pixel-based dimensions and blob count, so their contribution cannot be assigned specifically to physical size. WHOI included 2,499 usable measurement pairs. The Med row uses the restricted five-group comparison. Verified all 15 scores against saved predictions. [Design](DESIGN.md) · [Metrics](metrics.json)

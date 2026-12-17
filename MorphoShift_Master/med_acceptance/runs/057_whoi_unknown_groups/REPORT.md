# Five-way confidence rejection

A confidence threshold accepted most unknown crops. Thresholds were calibrated to retain about 95% of known crops on dates outside the fitting and scoring dates. Both heads exactly reproduced their five-way unfiltered decisions. The evaluation contained 2,499 known and 674 unknown crops on held-out scoring days. The unknown panels contained 320 neighboring diatoms and 354 nuisance crops. The archive had zero eligible entries under the exact proposed `Nitzschia` folder name, so the neighbor panel used four folders.

| Head | Known acceptance | Known correct and accepted | Neighbor acceptance | Nuisance acceptance | AUROC |
|---|---:|---:|---:|---:|---:|
| Concept | 94.72% | 73.91% | 93.44% | 86.44% | 0.611 |
| Image-only | 95.72% | 84.79% | 85.00% | 83.33% | 0.709 |

Both exceeded the 20% unknown acceptance threshold in both panels. Recomputed all rates and AUROCs from the score tables. These panels sample specific unknowns and do not estimate field prevalence. [Metrics](metrics.json) · [Audit](unknown_audit.json)

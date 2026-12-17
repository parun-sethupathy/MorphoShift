# MorphoShift backbone screen

**Decision. Keep the frozen Swin-Tiny backbone for this protocol.** Swin-Base had the highest clean macro-F1. PVT v2-B5 had the highest macro-F1 under Gaussian noise. TNT had the lowest average concept error. No single challenger met the promotion rule.

| Backbone | Clean macro-F1 | Noisy macro-F1 | Clean concept error | Noisy concept error |
|---|---:|---:|---:|---:|
| Swin-Tiny | 88.29% | 81.08% | 0.2607 | 0.2726 |
| Swin-Base | **89.10%** | 81.85% | 0.2700 | 0.2890 |
| PVT v2-B5 | 88.51% | **82.11%** | 0.2901 | 0.2985 |
| DaViT-Base | 87.21% | 79.32% | 0.3074 | 0.3187 |
| TNT-Base | 87.08% | 80.38% | **0.2599** | **0.2703** |
| BEiT v2-Base | 85.89% | 79.24% | 0.2633 | 0.2749 |
| ConvNeXt V2-Base | 83.21% | 74.98% | 0.3256 | 0.3417 |

Every model used 4,000 fitting crops and 1,000 noisy copies drawn from them. Three heads were trained per encoder, using the same 16 concept targets. Their mean predicted values, plus the same seven direct pixel measurements, went into the frozen 23-input EBM. The same 1,000 MedPlanktonSet crops from nine previously inspected source station-days were scored clean and with Gaussian noise at SD 0.03. These source-screen scores use a different sample from the earlier project development headline. Concept error is mean absolute error divided by the concept's fitting interquartile range, averaged across 16 learned measurements. Lower is better.

Swin-Base gained 0.81 clean and 0.77 noisy F1 points while increasing concept error. PVT v2-B5 gained 1.03 points under noise. Its paired 95% interval was −1.86 to +1.59 points, and noisy concept error increased from 0.2726 to 0.2985. TNT improved average measurement error slightly and lost 1.21 clean and 0.70 noisy F1 points. The pilot compares frozen checkpoints with a common head recipe. Differences in pretraining, feature widths and recipe fit limit claims about the architecture family or separate fine-tuning.

Replayed all fourteen sets of class predictions using the recorded 23 values and EBM. Verified matching fit and scoring manifests, identical direct values within each condition, and reported metrics and concept replacements. Med's reserved test and DA FlowCam stayed sealed. [Design](DESIGN.md) · [Leaderboard](leaderboard.json) · [Verification](verification.json) · [Extractor review](EXTRACTOR_REVIEW.md) · [Extractor pilot results](../084_grounded_concept_proposals/REPORT.md)

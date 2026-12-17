# Direct-measurement blur augmentation

**Decision. Keep the frozen EBM.** The paired arm cleared the clean guard and missed its prespecified defocus gain over the best matched control.

| EBM | Clean macro-F1 | Gaussian SD 0.03 | Simulated defocus | Simulated motion |
|---|---:|---:|---:|---:|
| Frozen | **86.50%** | 83.01% | 79.87% | 64.74% |
| Clean-repeat | 86.19% | 82.81% | 79.68% | 65.10% |
| Shuffled blur differences | 85.65% | **83.29%** | 82.48% | 74.94% |
| Paired blur measurements | 86.27% | 82.76% | **83.00%** | **76.95%** |

The paired fit gained 3.13 points under defocus over the frozen EBM and 0.52 points over the shuffled control. The paired station-day interval against shuffled was −0.05 to +1.42 points. Clean loss was 0.23 points versus frozen, within the 0.50-point guard. Motion blur gained 2.01 points against shuffled, with a +0.74 to +3.30 interval. Motion was secondary, and these scores come from simulated blur on previously used Med source days.

Three fitted heads used identical original crop weights, taxonomy labels, 23 named measurements, and three interactions. The augmentation changed the seven directly measured values and held the 16 archived values fixed in each pair. At evaluation each head saw the same full perturbed pipeline. Verified all 16 F1 and accuracy pairs from the prediction files and exact frozen replay in all four conditions. [Design](DESIGN.md) · [Metrics](metrics.json)

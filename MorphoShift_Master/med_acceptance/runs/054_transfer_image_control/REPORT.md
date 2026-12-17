# Image-only transfer control

The transfer drop affected both architectures. A balanced linear probe on the same frozen Swin features outscored the CBM on both external cohorts. The probe and CBM shared 16,852 Med fitting crops and the same 5,000 additional clean or noisy views. The probe learned taxonomy directly from image features. External truth was used only to score the existing cohorts. On the external five-group tasks, both models could predict any of the original 15 outcomes, with the same Chaetoceros probability aggregation.

| Cohort and condition | Noise-trained CBM macro-F1 | Noise-trained image-only macro-F1 |
|---|---:|---:|
| Med, released, 15 classes | 86.50% | 92.80% |
| WHOI, released, five groups | 50.73% | 58.02% |
| WHOI, simulated noise | 49.61% | 56.13% |
| Red Sea, released, five groups | 77.32% | 81.61% |
| Red Sea, simulated noise | 71.10% | 78.66% |

The image-only gain on released images was 7.29 points on WHOI (paired 95% interval +5.24 to +9.42) and 4.29 on Red Sea (+1.13 to +8.70). The clean-trained image-only probe scored 56.96% on released WHOI, 59.26% on noisy WHOI, 83.21% on released Red Sea, and 81.33% on noisy Red Sea. These scores cover different taxon mixtures and support. The difference between architectures combines concept representation and classifier choice. The initial external scoring attempt hit a float32 probability-sum assertion. Converting the scoring inputs to float64 resolved it with the same cached features and weights. Recomputed all 16 external scores and checked exact alignment with the saved CBM labels. [Metrics](metrics.json)

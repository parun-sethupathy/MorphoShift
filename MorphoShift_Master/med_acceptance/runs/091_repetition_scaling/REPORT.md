# Repetition scaling and joint reference substitution

Decision: retain the unscaled 23-concept head. On the same 7,790 development crops, reducing all EBM terms that use repetition helped under simulated motion blur, with a clean and Gaussian-noise cost. No tested factor met the joint promotion requirements.

| Arm | Clean | Gaussian noise | Defocus | Motion blur |
|---|---:|---:|---:|---:|
| Frozen primary | 86.50% | 83.01% | 79.87% | 64.74% |
| Repetition × 0.75 | 85.81% | 82.73% | 79.78% | 66.86% |
| Repetition × 0.50 | 85.52% | 82.33% | 79.68% | 68.65% |
| Repetition × 0.25 | 84.58% | 81.74% | 78.98% | 69.25% |
| All 23 clear-image reference values | 85.16% | 85.16% | 85.16% | 85.16% |
| Matched image-only | 92.82% | 88.60% | 91.72% | 84.45% |

Values are macro-F1. The quarter-scale model gained 4.51 points on motion blur, with a paired 95% interval of +1.97 to +7.43, and lost 1.92 clean points. The joint substitution feeds the same 16 archived extraction targets and seven clear-image pixel measurements to the frozen classifier in every condition. On motion blur its point estimate was 0.72 points above image-only, with a paired interval of −6.16 to +3.07. On clean crops it trailed image-only by 7.66 points. Treat the substitution as a diagnostic using access to the original image, with the reference values held fixed across conditions.

The verifier replayed 186,960 decisions. Both test reserves stayed sealed. [Metrics](metrics.json) · [Verification](verification.json)

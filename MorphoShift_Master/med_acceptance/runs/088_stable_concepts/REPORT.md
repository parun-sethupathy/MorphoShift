# Targeted measurement stability results

**Keep the current entropy and contour predictors.** Each challenger changed one part of the same no-gray, conditional-filter comparison.

## Direct normalized entropy

The 32-bin, percentile-normalized crop entropy was more stable under simulated brightening and less stable under darkening. Mean drift on the 266-crop exposure panel moved from **0.303 to 0.210** training IQR under brightening and from **0.347 to 0.374** under darkening. The 22-input EBM was refit on the same 16,852 training crops, with only the named entropy slot replaced.

| Condition, 7,790 source crops | Current macro-F1 | Direct entropy macro-F1 |
|---|---:|---:|
| Clean | 86.14% | 86.16% |
| Gaussian noise | 83.19% | 77.25% |
| Simulated defocus | 80.08% | 79.32% |
| Simulated motion blur | 66.37% | 65.84% |

The Gaussian-noise drop was **5.94 points** (paired 95% interval **−9.18 to −1.91**). The direct entropy missed the guard in both exposure directions taken together, and it missed the clean and noise confidence guards. The entropy uses the full crop, which includes background. It remains a separate measurement with its own ID. [Entropy metrics](entropy_metrics.json)

## Four-view contour predictor

On the frozen 1,000-crop source sample, four-view averaging cut the two contour-asymmetry errors by **15.66%** on 90-degree images. Clean error increased **9.84%**. The EBM received the same input values outside the two contour slots within each comparison.

| View | Single-view macro-F1 | Averaged macro-F1 | Difference in points (paired 95% interval) |
|---|---:|---:|---:|
| Clean | 90.30% | 90.01% | −0.28 (−0.86 to +1.43) |
| 90-degree rotated | 82.42% | 82.60% | +0.18 (−0.64 to +4.16) |

The rotation confidence interval crossed zero and the gain missed the one-point target. The tests use extracted reference values and simulated changes on previously inspected crops. All 66,320 saved decisions replayed. Both reserve sets stayed sealed. [Rotation metrics](rotation_metrics.json) · [Design](DESIGN.md) · [Verification](verification.json)

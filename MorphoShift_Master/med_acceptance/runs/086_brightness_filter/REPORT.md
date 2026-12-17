# Gray level and noise filtering in MorphoShift

**Decision. Keep the noise filter in the reference. Carry the no-gray head with the current filter as a challenger for fresh confirmation.** Under simulated Gaussian noise, filtering gained about 3.8 macro-F1 points with either head. Removing gray level had a small effect on the clean and Gaussian-noise scores and improved performance under simulated motion blur. The paired clean interval still allows a drop larger than the half-point tolerance.

## Four-way result

| Condition | Gray + filter | Gray + raw | No gray + filter | No gray + raw |
|---|---:|---:|---:|---:|
| Clean | **86.50%** | **86.50%** | 86.14% | 86.14% |
| Gaussian noise | 83.01% | 79.18% | **83.19%** | 79.33% |
| Simulated defocus | 79.87% | 79.87% | **80.08%** | **80.08%** |
| Simulated motion blur | 64.74% | 64.74% | **66.37%** | **66.37%** |

All values are macro-F1. Both heads were refit on the same 16,852 Med fitting crops with the same EBM recipe. The experiment used the same saved Swin-Tiny estimates and 7,790 previously inspected scoring crops from nine separate station-days. Filtering changes only the three grid-based pixel measurements. Raw means those measurements were calculated without smoothing. The refitted gray-plus-filter head exactly reproduced the saved run 044 predictions in all four conditions. [Frozen design](DESIGN.md) · [Metrics and per-class recall](metrics.json)

## What explains the changes

- **Gaussian noise.** The filter changed all 7,790 crops and added **3.83 points** with gray level (paired 95% interval **+1.01 to +5.50**) and **3.86 points** without it (**+1.46 to +5.17**). The difference between those filter gains was **+0.03 points** (−0.62 to +1.14). Removing gray level while keeping the filter gained **0.18 points** (−0.57 to +0.49). Removing both lost **3.68 points** (−5.29 to −1.32) versus gray-plus-filter.
- **Clean.** Removing gray level cost **0.36 points** (−1.05 to +0.13). The point estimate met the 0.50-point tolerance. The interval did not establish it. Under Gaussian noise, the no-gray point estimates also met the tolerance within each filter setting. The filtered and raw lower bounds were −0.57 and −1.16 points, respectively.
- **Simulated blur.** The filter changed no measurements under either blur condition. Refitting without gray level gained **0.21 points** under defocus (−0.45 to +0.63) and **1.63 points** under motion blur (**+0.86 to +2.50**). The comparison includes whatever interactions the EBM refit selected after removing gray level.

The results distinguish the usefulness of the filter from the usefulness of the gray-level class input on this screen. The no-gray filtered arm still uses a noise estimate to trigger preprocessing. A contender that restricts all quality cues to reporting would need a separate test of fixed smoothing. These simulated changes and reused source days leave real microscope transfer untested. Med reserve and DA FlowCam remained sealed.

The two focused tests passed. The saved heads replayed every decision and paired comparison. A separate review recomputed all 16 macro-F1 scores from the prediction tables. Joblib emitted a temporary-file tracking diagnostic during fitting, and both saved heads loaded and replayed successfully. [Replay record](verification.json)

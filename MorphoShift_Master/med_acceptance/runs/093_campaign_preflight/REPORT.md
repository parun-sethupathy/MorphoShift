# Run 093 · Campaign preflight

Date: 2 December 2026. This run opens the new training campaign (master context §7.2, step 1). It trained nothing and scored no reserved image.

## Result: all checks passed

| Check | Outcome |
|---|---|
| Lock file SHA-256 (split manifest, bundle, image-only checkpoint and metadata, repaired DA manifest) | 5 / 5 match |
| Med source MD5 (image ZIP, FeaturesV2, FeaturesV4, index CSV) | 4 / 4 match |
| Files pinned by `090_prelock/bundle.json` (Swin weights, projections, EBMs, code) | 18 / 18 match |
| Split roles | train 27,385 / 42 days; development 9,598 / 13; reserved 11,223 / 17; 15 classes in each |
| Station-day overlap between roles | 0 for every pair; ROI keys unique |
| Reserved ROIs in any stored prediction/score CSV under `runs/` | none found |
| Lock flags `med_reserved_test_scored`, `da_flowcam_reserved_test_scored` | both false |
| Environment | Python 3.13.1, torch 2.8.0+cu128, torchvision 0.23.0+cu128, RTX 4050 Laptop GPU (about 5 of 6 GiB free) |
| `090_prelock/frozen_inference.py --verify` | 180 / 180 class decisions matched across both heads, clean and noisy; maximum concept difference 0.0168 (clean), 0.0158 (noisy); 25 s |
| `090_prelock/freeze_comparator.py` (replay only, existing checkpoint) | macro-F1 clean 0.9282, noise 0.8860, defocus 0.9172, motion 0.8445, identical to the stored record; 16 s |
| Receipts `bundle.json`, `image_only.json`, `verification.json` | byte-identical before and after |

The reserve-leak scan only covers CSV files under `runs/` whose names contain "predict" or "score" and that have an `ROI` column. It supports, and does not prove, that the reserve is untouched.

## Files

- `check_lock.py`: hash, split and reserve-leak checker. Run it with the project venv and pass the project root as the argument.
- `check_lock.json`: full per-file results.
- `smoke_test_output.txt`: console output from both smoke tests.

## Next

Step 2 of §7.2: grouped concept-information diagnostics on the 42 training days, separating missing information, estimation error and head capacity.

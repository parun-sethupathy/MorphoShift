# Run 114: Phase F step 1, protocol draft, fresh Med day audit, pilot timings (amendment of 6 December 2026)

Written before any number of this run is produced.

## Purpose
Prepare the optimisation phase (Phase F) so that it can be pre-registered: a draft protocol with one declared
configuration per option, an audit of Med station-days that were never used, and pilot timings of the two
computations Phase F would repeat. This run scores nothing.

## Decisions it rests on (desktop session with the user, 6 December 2026)
Ordering (b) of run 113 `PHASE_F_PLAN.md` section 5, development window ending 27 December 2026, F2 augmentation first,
F1 fine-tuning of the last Swin-T stages second and only if time allows, F3 synthetic images excluded, a fair image-only
twin for every option, adoption rule of plan section 4 item 2. The Phase C sets are not accepted as secondary
confirmations yet (open user decision).

## What this run does
1. Reads only metadata: the Med split manifest (run 007) and the Zenodo image list (`list_of_images.csv`, ROI, class and
   station columns). No image is decoded. Output: `FRESH_DAYS.md`.
2. Times (a) one augmented view through the front end and library on 200 training crops and (b) 50 forward and backward
   steps of a Swin-T fine-tune of the last stages at batch 8 (falling back to 4 or 2 on memory errors). Training crops
   only. The timings are wall-clock seconds. No weight is saved, no score or accuracy is computed. Output: `PILOT.md`.
3. Writes `PROTOCOL_F.md` (marked DRAFT, not pre-registered) and `SUMMARY.md`.

## What this run does not do
No fold is scored. No model is fitted for use. SYKE 2022, DAPlankton and the Med reserved test images are never opened.
No earlier run folder, hash-locked file or run 108 frozen file is edited. No git, install, download or delete.
Pilot crops come from the 27,385 run 094 training crops only.

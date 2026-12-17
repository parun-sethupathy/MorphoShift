# Run 114 summary: Phase F step 1 (6 December 2026)

Folder: `runs/114_phase_f_protocol/`. Files: `AMENDMENT.md` (written first), `FRESH_DAYS.md`, `PILOT.md`, `PROTOCOL_F.md` (draft, not pre-registered), this summary. No fold was scored, no model fitted for use, and SYKE 2022, DAPlankton and the Med reserved images were not opened.

**Fresh Med days: none usable.** The Zenodo list has 76 station-days; the split manifest uses 72. The other four hold 162 crops, none of them in the 15 modelled classes (mostly ciliates and copepod nauplii). Fresh-day confirmation is empty, so SYKE 2022 is the only clean held-out set for an F model.

**Pilot timings** (200 training crops). One augmented view: the library is the cost, 1.05 s per crop in one process, which is 45 min (run 103 pooled pass) to 2 h per view over 27,385 crops; the Swin encode is 0.023 s per crop (10 min per view). Last-stage fine-tuning at batch 8 runs at 51 to 60 images per second with 0.45 GiB peak memory, no out-of-memory fall back needed, so one fit of about 18,000 crops x 3 epochs is about 20 min. Projections: F2 about 5 to 10 h wall, F1 about 4 to 5 h more, both well inside the window to 27 December.

**Protocol draft.** F2: two augmented views per crop (noise SD 0.01 to 0.05, blur radius 0.5 to 1.5), estimators cross-fitted in run 094's three outer folds, then run 108's head recipe refit in the five CV folds; twin is the run 090 image-only head on the same rows; motion blur held out as a transfer check. F1 (conditional): unfreeze `features[4:6]`, 3 epochs, lr 1e-5, clean crops, concept-regression backbone for the glass-box model and class-trained backbone for the twin. One configuration per model. Adoption rule unchanged from run 106 plus a full-pipeline noise condition. Freeze 27 December, then one SYKE 2022 pass in a declared order.

**Open for the user:** full-pipeline noise criterion; F1 objective for the glass-box backbone; Phase C sets as confirmations; readability thresholds; motion held out and F1 on clean only; checkpoints; twin recipe check. Details in `PROTOCOL_F.md` section 8.

# PROTOCOL_D_DAPLANKTON: DRAFT, not pre-registered

Draft of 6 December 2026 for review by the desktop session and the user. Binding only after a dated amendment written before any DAPlankton FlowCam image is decoded for scoring. **Built only from existing project documents** (`read_me_master_context.md` sections 3.2 and following, `research/literature/datasets_survey.md` and `datasets_protocols.md`, the guide briefing, the roadmap). Nothing in `DAPlankton/` or any DAPlankton folder was opened, listed or hashed for this draft. Facts that need the data are open items (section 9).

## 1. Purpose and the one-shot rule

The DAPlankton FlowCam reserve is the sealed cross-instrument test (17,808 crops). It is scored **once**. The guide briefing already says that a claim of transfer to a new microscope requires a separate compatible-label and measurement protocol, and that the FlowCam reserve stays reserved until that protocol qualifies. This draft is that protocol, with its weak points stated.

## 2. What is known from project documents

- DAPlankton (Batrakhanov et al. 2024, arXiv 2402.05615, ICIP): 111,924 images locally. **LAB** has 47,471 crops of 15 cultured labels on CytoSense, IFCB and FlowCam. **SEA** has 64,453 crops (31 classes; IFCB 51,622, CytoSense 12,831) and is a different, deferred task.
- Project roles (read_me_master_context 3.2): CytoSense fitting 11,209 crops, CytoSense early stop 1,978, IFCB labelled development 16,476, **FlowCam 17,808 future reserved test**, SEA deferred. The repaired split groups only image-content-confirmed near-identical pairs (19 pairs found; repaired manifest SHA-256 `94ab64778877071bb4649804b4493c845f791df24abafce3f42de6dc9d64e795`).
- Earlier development evidence (not reserve): pooled frozen Swin scored F1 0.9713 on the CytoSense source and 0.4682 on IFCB development; a fine-tuned ResNet-18 scored 0.9818 and 0.1797. That is the instrument gap to expect. Mask-reference concept routes were stopped; no DA concept model was validated.
- Published context: the paper's transfer accuracies are 67.0 +/- 1.6 with unlabelled-target adaptation (Deep MEDA) against a no-adaptation figure that two project notes give differently (28.9 +/- 0.5 in the guide briefing; 38.5 in the protocols note). **Which is right is an open item.** They use target images for adaptation, so a frozen-model number is a lower-effort reference, not a like-for-like.
- Med and DA CytoSense label lists have zero exact matches (read_me_master_context, item 11). The 15 LAB labels are cultured species; Med has 139 categories.

## 3. What is scored: two designs, choose before the amendment

**Design 1, zero-shot with taxonomic mapping (the run 099 recipe).** Frozen LIB-R4 v2 and the image-only head, trained on Med, scored on FlowCam crops of the LAB labels that map clearly to a Med class. Likely very few classes (open item). Honest, cheap, and probably too small to say much.

**Design 2, refit on the DA source, score FlowCam once (the Phase C recipe).** Frozen Swin-T, frozen run 044 estimators (zero-shot, as on ZooLake), frozen library code; heads and residual refitted on the DA **source** data (CytoSense fitting crops, with IFCB development used only for model-independent checks), in the 15 DA labels, so no label mapping is needed. LIB-R4 v2 recipe (primary), image-only run 092 head (primary paired comparator), LIB-R4 and LIB-D (the estimator-free version, the cleaner test of named measurements) as in runs 111 and 112. G1 off. Scored once on the 17,808 FlowCam crops, with the paired image bootstrap and, if sample or culture identifiers exist, a group bootstrap.

**Recommendation: Design 2 as primary, Design 1 only if at least five LAB labels map cleanly.** Design 2 asks the transferable question (do named measurements and the frozen estimators carry across instruments) in a label space that exists.

## 4. Instrument problems that must be declared

- **Pixel scale.** Library measurements such as `qc_log_major_px` are in pixels. FlowCam and CytoSense scale per pixel differs from IFCB, so size inputs are instrument-specific unless a physical scale is available (open item). Declare whether size columns are kept, rescaled or dropped (LIB-D without size is a possible further variant, declared before the pass, not chosen after).
- **Colour and grey.** FlowCam images are colour; the front end converts to grey (a declared disadvantage, as for ZooLake).
- **Cultures.** LAB images are single-clone cultures, so random splits leak and per-class accuracy can reflect culture appearance, not morphology. Use the repaired manifest groups; report that a culture-level result cannot be separated from a morphology result.
- **Estimators.** The 15 estimated inputs carry IFCB feature names and were never validated on FlowCam or CytoSense (ZooLake result: they still helped, but that is another camera).

## 5. Metrics and bootstrap

Macro-F1 (primary), accuracy, balanced accuracy, ECE (15 bins), Brier, per-class recall and F1, confusion matrix, Bray-Curtis. Paired image bootstrap, 2,000 draws, seed 42; if the manifest carries sample or culture groups, a group bootstrap alongside and the wider interval governs. Published numbers are quoted as context, with the adaptation caveat.

## 6. Success criteria

The roadmap sets **no numeric target** for DAPlankton (it lists it as "cross-instrument, descriptive"). Proposed, for the desktop session to confirm: report, do not pass or fail. The informative questions are the paired difference to image-only (after Phase C, a loss is the expectation) and whether LIB-R4 v2 beats LIB-D (the added value of the estimates). A transfer claim is made only if the result supports it under the compatible-label requirement of the briefing, and the one-shot result is reported whatever it shows.

## 7. Ordering with other work

DAPlankton is independent of SYKE 2022 in data, but a Phase F model scored on it would use up its one shot. Same options as in `PHASE_F_PLAN.md`; the recommendation there (score the declared Phase F model and the frozen v2 together, in one pass, if Phase F is run within a time box) applies here too.

## 8. Procedure

Amendment before any decode; smoke test on 50 source crops; one resumable chained background script; proof script and run 108 `frozen.json` check before and after; amendment older than the first FlowCam feature file and than `metrics.json`; no change to classes, split, weights or settings after the first FlowCam number.

## 9. Open items (member-list level only, after user approval)

1. The 15 LAB labels and counts per label and instrument; which map to Med classes (Design 1).
2. Whether FlowCam metadata give pixel scale, culture or sample identifiers.
3. The no-adaptation baseline of the paper (28.9 or 38.5).
4. Whether the repaired manifest of 17,808 FlowCam crops is intact and its hash matches.
5. Hash overlap of FlowCam crops with the CytoSense and IFCB source and development images.
6. Whether SEA IFCB images overlap SYKE (relevant to SYKE 2022 hygiene, not to this reserve).
7. The pass criterion (section 6).

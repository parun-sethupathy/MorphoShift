# PROTOCOL_D_SYKE2022: DRAFT, not pre-registered

Draft of 6 December 2026 for review by the desktop session and the user. Binding only after a dated amendment written before any SYKE 2022 image is decoded. **Built only from existing project documents** (roadmap, run 099, `research/literature/datasets_survey.md` and `datasets_protocols.md`, `read_me_master_context.md`). Nothing under `external_data/SYKE_2022/` was opened, listed or hashed for this draft. Every fact that needs the data is an open item (section 10), to be checked at member-list level only after the user approves.

## 1. Purpose and the one-shot rule

SYKE 2022 is the last untouched natural-community IFCB test set. The roadmap keeps it for **one-time confirmation** (phase D: "repair confirmation", scored once, reported whatever it shows). A model scored on it once cannot be re-scored after a change. It also stops being clean held-out data for any later model chosen after the score is seen (this is the ordering problem in `PHASE_F_PLAN.md`). The reserve is therefore scored in a single run, with every model and every metric declared beforehand, and never looked at otherwise.

## 2. What is known from project documents

- SYKE-plankton_IFCB_2022 (Kraft et al. 2022, Front. Mar. Sci., doi 10.3389/fmars.2022.867695): about 63,000 images, 50 class folders, CC BY 4.0, IFCB at the Utö station in the Baltic; about 509 MB; no feature files (survey, item 4). Same station and instrument as Utö 2021 (protocols note 48), which run 099 scored (mapped classes 36,922 crops, 4 Med classes).
- Roadmap status: "untouched, kept for confirming repairs". The Med reserve is spent, so SYKE 2022 (or fresh Med days) is the only place a repair can be confirmed.
- Leakage risk to check: DAPlankton SEA IFCB images are Baltic IFCB images and are very likely drawn from the same SYKE data (UNVERIFIED, protocols note 48); the SMHI/SYKE copy already held may equal part of SYKE 2022 (survey item 4).

## 3. Models scored (all frozen, zero-shot, nothing fitted or calibrated on SYKE 2022)

Same discipline as run 099: models, `evaluate.py` of run 097, `library.py`, `frozen.json` hashes are checked before running, and the run refuses to start if any hash differs. The front end is computed live from the image (grayscale `L`).

1. **LIB-R4 v2** (run 108 bundle `models.joblib`, 53 terms, hash-locked in `108_lib_r4_v2_freeze/frozen.json`). Its first held-out number (the amendment of run 108 said so).
2. **LIB-R4** (run 096, frozen), for the repair comparison named in the roadmap ("v2 against LIB-R4 on the same new data").
3. **Image-only** head of run 092 (the frozen head compared in earlier runs), as the cross-site comparator.
4. Descriptive: **REF044** (the old concept bottleneck model) and LIB-R0 as in run 099, if their frozen files are still valid.
5. If decision (b) of `PHASE_F_PLAN.md` is taken, the frozen Phase F model and its image-only twin are scored in the **same pass** (declared in the amendment before the pass).

Not used: any refit, per-site recalibration, EM prior estimation or concept re-standardisation (run 102 showed source-fitted calibration and EM hurt LIB-R4).

## 4. Class mapping (to be fixed in the amendment, before any decode)

Rule inherited from run 099: a SYKE folder is mapped only where the taxon lies inside the definition of one Med class; everything else is excluded, not scored and not used as a negative. Predictions outside the mapped set count as wrong. The mapping table of run 099 (Utö 2021: `Chaetoceros_sp` and `Chaetoceros_sp_single` to `Chaetoceros_spp`; `Pyramimonas_sp` to `Pyramimonas_spp`; `Cryptophyceae-Teleaulax` and `Cryptomonadales` to `Cryptophyceae`; five centric-diatom folders to `Centric_diatoms`) is the template. The protocol note (datasets_protocols, table row 89) expects only partial overlap for SYKE 2022: Chaetoceros, Pyramimonas, Prorocentrum, Cryptophyceae. **The 2022 folder list, and whether `Prorocentrum` has a folder this year, are open items.** The sensitivity S1 of run 099 (drop `Centric_diatoms`, score the three genus-level classes only) is kept as descriptive.

## 5. Cleaning

As run 099: unreadable files logged and dropped; MD5 of every archive member; same label keep one, conflicting labels drop all copies; class eligibility at least 30 cleaned crops; no size filter. Extra for this reserve: a **hash overlap check against the Utö 2021 archive and the DAPlankton SEA IFCB images** (counts reported; overlapping images dropped from the evaluation set and listed). A pHash check is optional and declared in the amendment if used.

## 6. Metrics

Primary: macro-F1 over the eligible mapped classes (Med-class predictions outside the mapped set count as wrong), with accuracy, balanced accuracy, ECE (15 bins), Brier, per-class recall and F1, Bray-Curtis on the class histogram, confusion matrix over all predicted classes, the prediction distribution per SYKE folder, residual decision share, library NaN rate, and the share of crops that triggered the noise-gated smoothing. The `Unclassifiable` folder, if present, is open-set descriptive only (not scored).

## 7. Bootstrap

Paired bootstrap with 2,000 draws, seed 42, resampling the IFCB sample bin (draws shared across models), 2.5% and 97.5% quantiles, using the corrected interval code of run 099 section 4.1 (predictions into unmapped Med classes stay in the confusion matrix). Secondary: day-clustered. State that bins of one week are not independent days.

## 8. Success criteria (from the roadmap, tightened by Phase C)

- **Tier B target:** macro-F1 of at least 0.82 on the mapped SYKE natural samples (roadmap section 5). Kraft's published F1 of 0.95 is a within-dataset classifier split and is comparable only if their split can be recovered (open item).
- **Repair confirmation:** LIB-R4 v2 minus LIB-R4, macro-F1 difference with a bin-bootstrap interval; the repair is confirmed only if the lower bound is above 0 (run 108 evidence was training-day CV only: 91.52 against 91.44). Phase C found no difference between the two (WHOI 2014, WHOI22), so a null result is the expected outcome; it is reported as such.
- **Cross-site claim:** the roadmap wanted LIB-R4 v2 to match or beat image-only under cross-site shift. Phase C found it behind by 4.5 to 17 points. For SYKE, run 099 had LIB-R4 tying image-only on macro-F1 with about +7 accuracy. **Decision needed from the desktop session before the amendment:** whether "match" means a non-inferiority margin (for example 1.0 point of macro-F1) or a paired interval that includes zero. Not chosen here.
- Every outcome is reported, whichever way it goes.

## 9. Procedure

Smoke test of 50 crops first (no scoring beyond a run-through check), then one full pass; a crashed pass may be resumed from completed chunks with unchanged code. No threshold, mapping or code path changes after any number is seen. The amendment is older than the first evaluation feature file and than `metrics.json`. Proof script (`hash ok 28 bad 0`, `compile ok`) and the run 108 `frozen.json` check before and after.

## 10. Open items (check at member-list level only, once the user approves)

1. Folder list and counts per folder of SYKE 2022; whether the layout equals Utö 2021 (`<class>/D########T######_IFCB114_#####.png`).
2. The folder-to-Med mapping (section 4), written into the amendment before any decode.
3. Whether an `Unclassifiable` folder exists and how large it is.
4. Archive MD5 versus the one recorded at download; whether the SMHI/SYKE copy overlaps.
5. Hash overlap with Utö 2021 and with DAPlankton SEA IFCB.
6. Whether Kraft's split can be recovered, to compare with F1 0.95.
7. The non-inferiority margin (section 8).
8. Whether the Phase F model is scored in the same pass (decision b).

# Run 100 - dated amendment: frozen-model external cross-site test on WHOI-Plankton 2014 (Martha's Vineyard)

**Date:** 3 December 2026.

**Status:** written before any WHOI image is decoded or scored. Before this document existed, only the member lists of the two WHOI zips (folder names, file names, counts per folder, instrument and year parsed from file names) and `external_data/WHOI_Kaggle_PROVENANCE.md` were read.

**Purpose:** a second external, cross-site check (after SYKE, run 099) of models that are already frozen. No model, threshold, library code or evaluator is changed. Nothing is fitted, tuned or calibrated on WHOI data. The design follows run 099 except where stated.

## 1. Data

- Archive: `external_data/WHOI_Kaggle_2014/whoi_plankton_2014_kaggle.zip`, SHA-256 `4c7b540d91213a54ee3ce915d89187b00fd47d3c9b1959047e971aae8ec85f39` (from the provenance log; `run.py` re-checks it). Read in place; nothing is extracted.
- Source: WHOI-Plankton (Sosik, Peacock, Brownlee 2015; Orenstein et al. 2015), Imaging FlowCytobot at the Martha's Vineyard Coastal Observatory (MVCO), third-party Kaggle mirror, licence Unknown (research evaluation only, not redistributed). Labels are the folder names. Test year 2014 (the Orenstein et al. 2015 test year). 329,832 PNG members under `2014/<class>/` plus 3 `Thumbs.db` (skipped).
- **Finding from the member list (correction to the brief and the provenance note):** the 2014 zip is not IFCB1-only. File names carry two instruments: `IFCB1_2014_...` (82,499) and `IFCB5_2014_...` (247,333). The independent all-years mirror (`whoi_plankton_kaggle_v2.zip`, another uploader) carries the same two instruments in the same WHOI class folders (IFCB5 from 2010 on), and the per-folder 2014 counts of the two mirrors agree exactly for every mapped folder. WHOI-Plankton is an MVCO-only dataset, and IFCB1 and IFCB5 are both MVCO instruments. **Decision:** the primary cohort uses both instruments (the whole 2014 test year of the mapped folders); the IFCB1-only subset, as literally specified in the brief, is a pre-declared descriptive sensitivity (S2, section 4).
- File-name form: `IFCBn_YYYY_DDD_HHMMSS_ROI.png`. Bootstrap group = instrument-specific sample bin `IFCBn_YYYY_DDD_HHMMSS` (a bin is one sample of one instrument).
- The all-years zip is not used (see 3.6). Med reserved data, the DAPlankton FlowCam reserve, and SYKE 2022 are not touched.

## 2. Class mapping (WHOI folder to Med class)

Rule (as run 099): a WHOI folder is mapped where its taxon lies inside the definition of one Med class. Two folders where WHOI is genus-level and the Med class is one species are mapped as stated judgment calls (below); they are dropped in sensitivity S1. Everything else is excluded (not scored, not used as a negative).

| WHOI folder (2014) | Crops (IFCB1 / IFCB5) | Med class | Call |
|---|---|---|---|
| `Asterionellopsis` | 128 (19 / 109) | `Asterionellopsis_cf._glacialis` | **Judgment call.** WHOI is genus level; the Med class is the glacialis-like Asterionellopsis morphotype. A. glacialis is the usual Asterionellopsis at MVCO, but the genus folder is not guaranteed to be inside the Med class. Dropped in S1. |
| `Chaetoceros` (plain folder only) | 1,871 (681 / 1,190) | `Chaetoceros_spp` | Genus match, as run 099 (`Chaetoceros_sp` -> `Chaetoceros_spp`). Caveat: the Med class excludes the C. curvisetus / pseudocurvisetus group and WHOI has no separate folder for it, so a few curvisetus-like chains may sit in this folder. Not a species-vs-genus call (genus folder to genus-level class), so kept in S1. |
| `Leptocylindrus` | 4,246 (779 / 3,467) | `Leptocylindrus_spp` | Genus match. |
| `Thalassionema` | 35 (1 / 34) | `Thalassionema_spp` | Genus match. Near the 30-crop eligibility line. |
| `Rhizosolenia` | 2,199 (169 / 2,030) | `Proboscia_spp._Rhizosolenia_spp` | Genus inside the Med class. |
| `Prorocentrum` | 168 (91 / 77) | `Prorocentrum_redfieldii` | **Judgment call.** WHOI is genus level; the Med class is one species. Mapped because it is the only Prorocentrum class the frozen models have, so the genus has no better target; but other Prorocentrum species are not inside the Med class definition. Dropped in S1. |
| `Pyramimonas_longicauda` | 21 (21 / 0) | `Pyramimonas_spp` | Species inside the Med genus class (not a judgment call). Expected below 30 crops (see 3.4). |

Pre-clean mapped total 8,668 crops (IFCB1 1,761; IFCB5 6,907), 7 Med classes.

**Excluded, with the reason:**
- `Thalassiosira` (664) and `Thalassiosira_dirty` (190): WHOI is genus level and spans both Med `Thalassiosira_gravida` and the Med `Centric_diatoms` catch-all (run 099 sent T. levanderi to `Centric_diatoms`, not to T. gravida). The folder is therefore not inside any single Med class. Not mapped.
- `Chaetoceros_didymus` (11), `Chaetoceros_didymus_flagellate` (1), `Chaetoceros_flagellate` (4), `Chaetoceros_other` (9), `Chaetoceros_pennate` (6): excluded as the brief asks. The `_flagellate` / `_pennate` folders are interaction classes (Chaetoceros with an attached flagellate or pennate), and `_other` is undefined; C. didymus would lie inside `Chaetoceros_spp` but is excluded too, to keep the mapped Chaetoceros set to the single plain folder (31 crops in all; no effect on eligibility).
- `Leptocylindrus_mediterraneus` (31): excluded. WHOI annotates it as its own morphotype (often carrying epiphytic flagellates), and Med splits Leptocylindrus-like forms (a separate `Tenuicylindrus_belgicus` class); whether the Med `Leptocylindrus_spp` class contains L. mediterraneus is not documented, so it is not guessed.
- No WHOI 2014 folder for: `Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus`, `Hemiaulus_hauckii_Hemiaulus_sinensis`, `Haslea_silbo`, `Tenuicylindrus_belgicus`, `Cryptophyceae`, `Scrippsiella_acuminata_like`, `Centric_diatoms` (WHOI centrics are resolved to genera; none is mapped to the catch-all, to avoid a second judgment-call class). These Med classes are absent from the test; the models can still predict them, and such predictions count as wrong.
- All other folders (`mix` 266,156, `detritus` 36,346, `dino30`, `Cylindrotheca`, `Guinardia_*`, `Skeletonema`, `Pseudonitzschia`, ciliates, flagellates, ...): no Med counterpart chosen. `Skeletonema` is a centric diatom but is not mapped to `Centric_diatoms` (same reason as above).

## 3. Cohort and cleaning

1. Test set = all mapped 2014 crops above (both instruments).
2. **Size cap:** any mapped class above 6,000 crops after cleaning is reduced to 6,000 by seeded random sampling (seed 42, `pandas.sample(random_state=42)`). From the member counts no class reaches 6,000 (largest: Leptocylindrus 4,246), so the cap is not expected to bind.
3. **Exact duplicates:** every PNG member of the 2014 zip (all folders, including `mix`, `detritus` and excluded folders) is hashed (MD5 of the bytes). Same Med label: keep the first path in sorted order, drop the others. Conflicting labels (two Med classes, or one mapped and one excluded folder): drop every mapped copy. All drops are counted in `run_log.txt` and `config.json`.
4. **Class eligibility:** a mapped class with fewer than 30 cleaned crops is reported (count and prediction distribution) and **removed from the scored cohort** (macro-F1, accuracy, calibration and bootstrap alike). This differs in wording from run 099, where no class fell below 30; it is set so that the 097 point estimates and the local bootstrap use exactly the same rows (sklearn would otherwise count a below-threshold row's prediction as a false positive in the point estimate but drop it from the bootstrap confusion matrix). `Pyramimonas_spp` (21 crops) is expected to be removed this way.
5. **Fallback (declared, conditional):** if the eligible cleaned primary cohort has fewer than 5,000 crops, the year 2013 of the same mapped folders is added from `WHOI_Kaggle_all/whoi_plankton_kaggle_v2.zip`, deduplicated by file name. From the member counts the primary cohort is about 8,650 crops, so the fallback is not expected to trigger; if it does trigger, `run.py` stops and the fallback is run as a separate, logged step with unchanged scoring code. (Under the brief's IFCB1-only reading, 1,761 crops, the fallback would have been needed; that is one more reason for the both-instrument primary in section 1.)
6. **Unreadable files** (PIL cannot decode, or a measurement raises) are logged and dropped from every model.
7. No size filter, no pHash comparison against Med data (the models never saw WHOI data), no other exclusion.

## 4. Metric and comparisons

- **Primary metric:** macro-F1 over the eligible mapped classes (expected six: Asterionellopsis, Chaetoceros_spp, Leptocylindrus_spp, Thalassionema_spp, Proboscia/Rhizosolenia, Prorocentrum_redfieldii). A prediction of any other Med class (15-way argmax) counts as wrong. Nothing is merged or relabelled. Accuracy over the scored crops is also reported.
- **Primary comparison:** `LIB_R4` minus `REF044`, macro-F1 difference in percentage points, paired bootstrap, 2,000 draws, seed 42, resampling = sample bin, draws shared across models, 2.5% / 97.5% quantiles (run 042 convention, with the run 099 section 4.1 local bootstrap that counts out-of-set predictions as wrong; a self-test checks it equals `prior.interval` when all predictions are in-set, and `run.py` asserts its unit-weight point difference equals 097 `paired()["diff_pp"]`). **Superiority iff the lower bound is above 0.** Every outcome is reported.
- **Secondary (descriptive, no multiplicity adjustment):**
  - macro-F1 differences, same bootstrap: `IMG090` - `LIB_R4`, `IMG092` - `LIB_R4`, `LIB_R0` - `REF044`, `LIB_R4` - `LIB_R0`; and, for continuity with run 099, `NOGRAY086` - `REF044`;
  - accuracy differences `LIB_R4` - `IMG090`, `LIB_R4` - `IMG092`, `LIB_R4` - `REF044`, bin-clustered bootstrap (run 099 `posthoc_accuracy.py` method: 2,000 draws, seed 42, bins resampled with replacement), here pre-declared;
  - ECE (15 bins) and Brier per model; per-class recall and F1; prediction distribution per WHOI folder (including below-threshold folders); share of predictions outside the mapped classes; `LIB_R4` residual decision share; library NaN rate; noise-gated smoothing share; a confusion matrix over all 15 predicted classes.
- **S1 (descriptive):** drop the two species-vs-genus judgment-call classes (`Asterionellopsis_cf._glacialis`, `Prorocentrum_redfieldii`); same scores and macro-F1 comparisons on the remaining eligible classes (expected: Chaetoceros_spp, Leptocylindrus_spp, Thalassionema_spp, Proboscia/Rhizosolenia).
- **S2 (descriptive):** IFCB1-only crops of the primary cohort, classes re-checked for the 30-crop rule within the subset; same scores and macro-F1 comparisons.

## 5. Procedure, frozen

- Models, evaluator (`097_reserved_test/evaluate.py`), `library.py`, `frozen.json` and the run 044 `config.json` are unchanged; `run.py` refuses to run if the SHA-256 of any file in `097_reserved_test/frozen.json` differs (the two `DATA_ROOT/Features*.zip` entries are skipped: no recorded IFCB features are read).
- Front end computed live from the image (PIL grayscale `L`), exactly as run 099 (Swin features, direct measurements via the evaluator's `prior`, run 044 noise-gated smoothing threshold, `library.measure` with the bundle's columns and median fill).
- `predict_all(fe, L, rec16 = zeros, covered = all False, ...)`. No recorded features exist, so there is no intervention test and the intervened variant is not reported.
- Smoke test first (50 crops, run-through only), then one full pass, resumable from completed chunks with unchanged code. Modest GPU batches (8), as run 099, since another job may share the GPU.
- No threshold, mapping or code path is changed after results are visible.

## 6. Expected context (stated beforehand, not a hypothesis test)

A different ocean (NW Atlantic coastal), older IFCB generations (IFCB1/IFCB5) with different optics and pixel size, and genus-level WHOI labels. Run 099 (SYKE) gave `LIB_R4` - `REF044` +2.82 pp [1.79, 4.05]; the Med reserved result was +4.04 pp. A smaller or negative effect here is plausible and will be reported as found. Orenstein et al. 2015 (90.8% accuracy on 2014, different class set, models trained on WHOI) is context only.

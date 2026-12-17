# Run 099 - dated amendment: frozen-model external confirmation on SYKE Utö 2021

**Date:** 3 December 2026.

**Status:** written before any Utö 2021 image is decoded or scored. Before this document existed, only the following was read from the archive: the member list (folder names, file names, counts) and the dataset information PDF. The user approved the route while away.

**Purpose:** an external, cross-site check of models that are already frozen. No model, threshold, library code or evaluator is changed. Nothing is fitted, tuned or calibrated on Utö 2021.

## 1. Data

- Archive: `external_data/SYKE_Uto2021/phytoplankton_Uto_2021_labeled.zip`, MD5 `aaafe8b377ff8a8516ca65858c32440b` (verified before this amendment; `run.py` re-checks it).
- Source: Kraft et al. (SYKE), Baltic Sea IFCB (unit IFCB114) at the Utö station, 59 sample bins, one sample per week through 2021 plus extra seasonal samples. Labels are the folder names, assigned by expert taxonomists. A separate `Unclassifiable` folder (94,028 images) and 49 labeled class folders; 151,286 archive members in total.
- Filenames carry the IFCB bin and ROI: `D20210601T120001_IFCB114_01623.png`. Bin id = `D########T######_IFCB###` (all 59 bins parse).
- `SYKE_2022` is not scored in this run. It stays a future validation cohort. Med reserved data and DAPlankton FlowCam data are not touched.

## 2. Class mapping (SYKE folder to Med class)

Rule: a SYKE folder is mapped only where the taxon lies inside the definition of one Med class. Everything else is excluded (not scored, not used as a negative).

| SYKE folder | Crops | Med class | Justification |
|---|---|---|---|
| `Chaetoceros_sp` (chain) | 693 | `Chaetoceros_spp` | Genus match; Med class is the genus-level class for Chaetoceros other than the C. curvisetus / pseudocurvisetus group. |
| `Chaetoceros_sp_single` | 571 | `Chaetoceros_spp` | Same genus, single cells. |
| `Pyramimonas_sp` | 8,422 | `Pyramimonas_spp` | Genus match. |
| `Cryptophyceae-Teleaulax` | 16,952 | `Cryptophyceae` | Teleaulax is a cryptophyte genus. |
| `Cryptomonadales` | 525 | `Cryptophyceae` | Cryptomonadales is the cryptophyte order; same class. |
| `Centrales_sp` | 92 | `Centric_diatoms` | Exact taxon meaning (unresolved centric diatoms). |
| `Skeletonema_marinoi` | 7,402 | `Centric_diatoms` | Centric diatom; no dedicated Med class for the genus. |
| `Thalassiosira_levanderi` | 2,008 | `Centric_diatoms` | Thalassiosira species other than T. gravida. It is NOT mapped to `Thalassiosira_gravida`: the species differs. |
| `Cyclotella_choctawhatcheeana` | 199 | `Centric_diatoms` | Centric diatom. |
| `Melosira_arctica` | 58 | `Centric_diatoms` | Centric diatom. |

Pre-clean total 36,922 crops (arithmetic corrected from 36,913 before any scoring; the folder counts are unchanged), 4 Med classes.

**Judgment calls, stated so they are not hidden.** `Centric_diatoms` is a broad Med catch-all and the five SYKE folders in it are morphologically diverse (Skeletonema is a chain-former). Mapping them is defensible by taxonomy, but the Med training distribution of that class may differ. Because of this, a descriptive sensitivity analysis (S1, section 4) drops `Centric_diatoms` entirely and scores the three genus-level classes only. The primary analysis keeps the mapping above and is not changed after seeing results.

**Not mapped and why (none can be scored without guessing):**
- No Utö folder exists for: `Chaetoceros_curvisetus_*`, `Asterionellopsis`, `Leptocylindrus`, `Thalassionema`, `Hemiaulus`, `Haslea`, `Tenuicylindrus`, `Proboscia/Rhizosolenia`, `Thalassiosira_gravida`, `Prorocentrum_redfieldii` (the Utö folder list has no Prorocentrum at all), `Scrippsiella_acuminata_like`. These Med classes are absent from the test; the model can still predict them, and such predictions count as wrong.
- Present SYKE taxa with no Med counterpart, excluded: all cyanobacteria, euglenophytes, dinoflagellates (`Heterocapsa_*`, `Dinophyceae`, `Gymnodiniales`, `Peridiniella_*`, `Amylax`, `Dinophysis`, `Gonyaulax`, ...; Heterocapsa is not Scrippsiella), pennate diatoms (`Pennales_*`, `Ceratoneis_closterium`, `Licmophora`, `Nitzschia`, `Pauliella`), chrysophytes, chlorophytes, `Katablepharis_remigera` (a katablepharid, not Cryptophyceae), ciliates, `Mesodinium_rubrum`, `Heterocyte`, and `Unclassifiable`.

## 3. Cohort and cleaning

1. Test set = all mapped crops above (the whole mapped Utö 2021 set). No subsampling, no train/validation split.
2. **Unreadable files** (PIL cannot open or decode, or the measurement code raises) are logged by path and dropped from every model. They are not scored.
3. **Exact duplicates:** every archive member (all folders, including `Unclassifiable` and excluded folders) is hashed (MD5 of the file bytes).
   - Identical bytes, same Med label: keep the first path in sorted order, drop the other copies.
   - Identical bytes whose labels conflict (two different Med classes, or one mapped and one excluded or unclassifiable folder): drop all copies, since the label is ambiguous.
   - All drops are counted and listed in `run_log.txt` and `config.json`.
4. **Class eligibility:** the macro average covers the mapped Med classes that have at least 30 cleaned crops. A mapped class below 30 would be reported and left out of the macro average.
5. No pHash comparison against the Med image zip or SYKE 2022 is run (not needed for frozen-model confirmation; the models never saw SYKE data).
6. No size filter and no other exclusion.

## 4. Metric and comparisons

- **Primary metric:** macro-F1 over the eligible mapped classes (expected: `Chaetoceros_spp`, `Pyramimonas_spp`, `Cryptophyceae`, `Centric_diatoms`). A prediction of any other Med class counts as wrong (it lowers recall of the true class and counts as no true positive). Predictions outside the mapped set are never merged or relabelled. Accuracy over the cleaned crops is also reported.
- **Primary comparison:** `LIB_R4` minus `REF044`, macro-F1 difference in percentage points, paired bootstrap with 2,000 draws, seed 42, resampling groups = IFCB sample bin (58 or so bins), draws shared across models, same interval convention as run 042 (2.5% and 97.5% quantiles of the paired difference).
- **Secondary (descriptive, no multiplicity adjustment):**
  - `IMG090` vs `LIB_R4`;
  - `LIB_R0` vs `REF044`;
  - also reported, same method: `LIB_R4` vs `LIB_R0`, `IMG092` vs `LIB_R4`, `NOGRAY086` vs `REF044`.
- **S1 (descriptive sensitivity):** the same scores and comparisons on the `Chaetoceros_spp` / `Pyramimonas_spp` / `Cryptophyceae` crops only, with those three classes as the macro average.
- **Superiority** is claimed for the primary only if the lower bound is above 0. Every outcome is reported, whichever way it goes. If `LIB_R4` loses, the report says so.
- **Also reported:** per-class recall and F1, full prediction distribution per SYKE source folder (including the share of predictions that fall outside the mapped classes), `LIB_R4` residual decision share, library NaN rate, share of crops that triggered the noise-gated smoothing, and a confusion matrix over all 15 predicted classes.

### 4.1 Implementation note: interval code (declared deviation)

Run 097's `paired()` calls `prior.interval`, which builds per-group confusion matrices with `sklearn.metrics.confusion_matrix(labels=classes)`. With a class subset, sklearn drops any sample whose predicted label is not in `classes`, so predictions into the other 11 Med classes would silently vanish from the bootstrap instead of counting as wrong. That contradicts the rule above.

`run.py` therefore carries a local copy of the run 042 bootstrap (same seed 42, same 2,000 multinomial draws, same quantiles) that adds one extra "other predicted class" label to the confusion matrix and averages F1 over the mapped classes only. A self-test in `run.py` checks that, when every prediction lies inside the class set, it reproduces `prior.interval` exactly. Point estimates still come from the 097 `scores()`, which handles out-of-set predictions correctly, and `run.py` asserts that the point difference of the local code equals 097's `paired()["diff_pp"]`.

## 5. Procedure, frozen

- Models, evaluator (`097_reserved_test/evaluate.py`), `library.py`, `frozen.json`, and the run 044 `config.json` are unchanged. `config.json` records their hashes, and `run.py` refuses to run if the SHA-256 of any file listed in `097_reserved_test/frozen.json` differs. The two `DATA_ROOT/Features*.zip` entries are skipped because this run never reads recorded IFCB features.
- Front end is computed live from the image (PIL grayscale `L`): Swin features and direct measurements through the evaluator's `prior` functions, conditional smoothing with the run 044 threshold, library through `library.measure` (columns and median fill from the model bundle).
- `predict_all(fe, L, rec16 = zeros, covered = all False, models, schema)`. There are no recorded IFCB features for this data, so the intervened variant is meaningless and is not reported.
- Smoke test first (50 crops, no scoring beyond a run-through check), then one full pass. If the pass crashes it may be resumed from completed chunks with unchanged code.
- No threshold, class mapping, or code path is altered after results are visible. Findings guide the report only. Any repair of the models needs new confirmation data (SYKE 2022 is the intended one).

## 6. Expected context (stated beforehand, not a hypothesis test)

This is a different ocean (brackish Baltic), a different IFCB unit, and different taxa within the mapped genera. The Med reserved result was +4.04 pp for `LIB_R4` over `REF044`, with `IMG090` ahead of both. A smaller or negative effect here is plausible and will be reported as found.

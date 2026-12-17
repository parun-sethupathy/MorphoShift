# PROTOCOL_SYKE2022_FINAL

**FINAL, to be copied into the scoring run's AMENDMENT.md.** Written in run 117 (7 to 8 December 2026) from the run 113 draft `PROTOCOL_D_SYKE2022.md`. Every open item of the draft's section 10 is closed below, using the desktop session's decisions of 7 December 2026 (brief `research/phase_d_prep_brief.md`; the user delegated all decisions while away) and the member-list facts in `SYKE_MEMBERS.md`. No SYKE 2022 image has been decoded. The scoring run's amendment must carry a date and time older than its first feature file and than its `metrics.json`. The only item left for the scoring run is filling the `<run 118>` placeholders (section 3). The desktop session reviewed run 117 on 8 December 2026 and settled its four open points (bootstrap and sign rule, Tier B, GPU timing, F1 front end); they are written into sections 3, 7, 8 and 9.

## 1. Purpose and the one-shot rule

SYKE-plankton_IFCB_2022 is the confirmation set for the frozen models: it is scored **once**, in a single pass, with every model and metric declared here, and everything is reported whatever it shows. After the pass, it is no longer clean held-out data for any model chosen after seeing its numbers. DAPlankton SEA IFCB holds the same images (re-encoded copies of 31 of its classes, `SYKE_MEMBERS.md`), so the pass also uses up SEA IFCB as an independent test.

## 2. Data (member-list facts, run 117)

- `external_data/SYKE_2022/phytoplankton_labeled.zip`, MD5 `7fadc894fa922a4e770937c9fb2ac08e` (equals the download record; `score_syke.py` re-checks it). 63,074 PNG images (8-bit grey, native IFCB crop sizes) in 50 class folders under `labeled_20201020/`, plus the info PDF. No `Unclassifiable` folder, so there is no open-set analysis.
- Origin (info PDF): IFCB at Utö, 2017 and 2018 (62 samples), and ferrybox samples run in the laboratory, 2016 and 2019 (52 samples). This is a curated labelled set (Kraft et al. 2022 trained their CNN on it), not a run of whole natural samples, and the class mix is the curators'.
- **File names carry no sample, bin or date** (`<old class>_<n>.png`), and the PNG and zip time stamps are export dates. Images cannot be assigned to samples.
- Member list and hashes: `runs/117_phase_d_prep/syke2022_members.csv`, SHA-256 `5702168b1f86b6dbac75cee331aa8cdb3f630cd14decec399366379543ec4fab`. Overlap drop list: `syke2022_overlap_drop.csv`, SHA-256 `a5c1d3f7397d29c75a181ab55680143f031160c6b5e70b9e62b3244b79cd4109` (header only; 0 rows). `score_syke.py` refuses to run if either hash differs.

## 3. Models (one pass, this order; all zero-shot; nothing fitted, calibrated or thresholded on SYKE 2022)

1. **LIB-R4 v2** (`V2`): run 108 `models.joblib` (SHA-256 `73e148a792e772ab665da0e8e0dd83131304ebe13ee963779f150b6639140e40`, hash-locked with 11 other files in `108_lib_r4_v2_freeze/frozen.json`). Inputs are built from the bundle exactly as run 108 built its estimate view. Run 117 checked this: `score_syke.v2_inputs` reproduces run 108's matrix on all 27,385 Med training crops with maximum difference 0.0 (`v2_inputs_check_out.json`).
2. **LIB-R4** (`LIB_R4`): run 096 bundle through run 097 `evaluate.predict_all`, as in run 099.
3. **Image-only** (`IMG092`): run 092 head, the paired comparator.
4. **Phase F models frozen in run 118:** `F2` (F2 model) and `F2_TWIN` (its image-only twin), always; `F1` and `F1_TWIN` only if F1 passes adoption in run 116. Paths and SHA-256: `<run 118>`. Run 118 fills them in its freeze amendment and in the `PHASE_F` table of `score_syke.py`, and writes `SCORING_ENTRIES.md` in its folder, with exactly one line `F1 scored: yes` or `F1 scored: no` and the SHA-256 of every Phase F file. Required formats:
   - A glass-box model is a bundle in run 108 format (keys `LIB_R4_v2` or `head`, `ridge`, `pca`, `names`, `library_columns`, `library_fill_median`, `swap`, `kept_input_columns`, `schema_23`).
   - A twin is an image-only estimator with `predict_proba` over 386 Swin features.
   - F2 and its twin use the frozen Swin front end and the frozen run 044 estimators.
   - **F1 front end (second pass).** F1 changes the encoder, so each F1 entry also names an `encoder` file: a torch file `{"blocks": state_dict of features[4:6]}`, loaded with `weights_only=True` into the frozen `features[:6]`. The F1 glass-box entry also names its 16-concept `estimators` (run 044 format, one file per seed, read by the frozen `restore(path, 386, 16)`). For each distinct F1 encoder, `score_syke.py` runs a second Swin pass over the same crops through the frozen `prior.encode` (same preparation, fp16 rounding and image-size columns). The F1 glass-box model then gets its estimates from its own estimators and its residual from its own features; the F1 twin reads its own features. Library columns and direct measurements are shared. A crop that fails in either pass is dropped from every model.
   - **Gate.** The F1 path runs only if `SCORING_ENTRIES.md` says `F1 scored: yes` and lists the SHA-256 of every F1 file (bundle, encoder, estimators); `--full` refuses to start if this does not match the `PHASE_F` table. With `F1 scored: no`, the F1 entries are ignored. `--full` also refuses to start without `SCORING_ENTRIES.md` or with unfilled F2 entries.
   - Run 117 tested the F1 path (`score_syke.py --selftest-f1`, `smoke_uto/selftest_f1/selftest_report.json`). With the frozen encoder's own blocks, the frozen run 044 estimators, the run 108 bundle and the run 092 head standing in for the F1 files, the second pass reproduced the first exactly (maximum difference 0.0), and the stand-in F1 and F1 twin predicted exactly as V2 and IMG092 on all 20 Utö crops. This tests the plumbing only. The smoke test with the real run 118 files comes after run 118 (section 9).
5. Descriptive: **REF044** and **LIB-R0**. Both are among the run 097 frozen files and verified at start (`frozen checks ok: 097 23 108 12` in the smoke log).

The run refuses to start if any file in run 097 `frozen.json` (except the two recorded-feature data entries, never read here) or run 108 `frozen.json` differs. The front end is computed live from the image (grey `L`): Swin features, direct measurements with the run 044 noise gate, library columns plus `qc_log_major_px`. There are no recorded IFCB features, so no intervened variant is computed.

## 4. Class mapping (fixed here, before any decode)

Rule of run 099: a folder is mapped only where the taxon lies inside the definition of one Med class. Everything else is excluded, not scored and not used as a negative. Predictions of any other Med class count as wrong. Full table with reasons: `SYKE2022_MAPPING.csv`.

| Med class | SYKE 2022 folders | Images |
|---|---|---:|
| Chaetoceros_spp | Chaetoceros_sp (1,382), Chaetoceros_sp_single (213) | 1,595 |
| Pyramimonas_spp | Pyramimonas_sp | 1,224 |
| Cryptophyceae | Cryptophyceae-Teleaulax (6,830), Cryptomonadales (713) | 7,543 |
| Centric_diatoms | Centrales_sp (480), Skeletonema_marinoi (4,128), Thalassiosira_levanderi (2,537), Cyclotella_choctawhatcheeana (102), Melosira_arctica (43) | 7,290 |

Total 17,652 images, 4 Med classes, the same ten folders as run 099. **`Prorocentrum_cordatum` (276) has a folder this year but is not mapped**: the only Med Prorocentrum class is *P. redfieldii*, a different species (same reasoning as *T. levanderi* not going to `Thalassiosira_gravida`). `Beads` are excluded. Sensitivity **S1** (descriptive): drop `Centric_diatoms`, score the three genus-level classes only.

## 5. Cleaning

As run 099: every member's MD5 comes from the run 117 member list; same bytes with the same label keep the first path in sorted order; same bytes with conflicting labels (including an excluded folder) drop all copies (run 117 found no duplicate bytes at all); crops the image loader or the measurement code cannot process are logged and dropped from every model; a class needs at least 30 cleaned crops to enter the macro average; no size filter. Byte-hash overlap with Utö 2021 and with DAPlankton SEA IFCB: 0 images (run 117), so nothing is dropped for overlap. As decided, no pHash is run. Content copies in SEA IFCB therefore stay undetected. That does not matter for leakage, because no model in the pass ever saw a DAPlankton SEA image.

## 6. Metrics

Primary: macro-F1 over the eligible mapped classes, with predictions outside them counted as wrong. Also reported: accuracy, balanced accuracy, ECE (15 bins) and Brier score over all 15 predicted classes, per-class recall and F1, Bray-Curtis on the class histogram, the confusion matrix against all 15 predicted classes, the share of predictions outside the mapped classes, the prediction distribution per SYKE folder, the residual decision share (V2, LIB-R4 and each Phase F glass-box model), the library NaN rate, and the noise-gated share. S1 as above.

## 7. Intervals (changed from the draft: SYKE 2022 has no sample bins)

The bin bootstrap of the draft cannot be run, because no image can be assigned to a sample (section 2). Two paired bootstraps are computed instead, each with 2,000 draws, seed 42, 2.5% and 97.5% quantiles, draws shared across models, and the corrected handling of run 099 section 4.1 (predictions outside the mapped classes stay in the confusion matrix as an "other" column):

1. **Image bootstrap:** images resampled. It treats crops as independent, which they are not (many crops come from one of about 114 samples), so it is too narrow.
2. **File-index block bootstrap:** blocks of 100 consecutive file indices within one file-name prefix, resampled whole. If the indices follow export order, a block holds crops from few samples. This is an assumption, not a known fact.

**The wider interval governs** (accepted by the desktop session, 8 December 2026). A comparison is judged on the governing interval: the lower of the two lower bounds and the higher of the two upper bounds. About 114 samples lie behind the 17,652 mapped crops, and neither interval can resample whole samples, so **both intervals are optimistic** (too narrow). The report must say so next to every interval.

## 8. Criteria (decided 7 December 2026)

- **Cross-site claim (non-inferiority):** LIB-R4 v2 matches the image-only head if the governing lower bound of (V2 minus IMG092) macro-F1 is above **-1.0 point**.
- **Repair confirmation:** the governing lower bound of (V2 minus LIB-R4) is above **0**. Phase C found no difference between the two, so a null result is expected and is reported as such.
- **Tier B target:** V2 macro-F1 of at least **0.82** (point estimate; intervals reported; kept by the desktop session on 8 December 2026 with this caveat). Caveat: Kraft's 0.82 is a weighted F1 on their natural-sample evaluation set (59 samples, Utö 2021, per `research/literature/datasets_protocols.md`), not a macro-F1 on four mapped classes of a curated set, so meeting or missing it compares two different measures.
- **Each Phase F glass-box model:** the same two comparisons, against its own twin (non-inferiority, margin -1.0) and against LIB-R4 v2 (superiority, lower bound above 0), and the same Tier B check.
- **Per-class sign rule (desktop session, 8 December 2026).** Any "better" or "worse" verdict also needs the per-class F1 difference to have the same sign in at least 3 of the 4 mapped classes; otherwise the verdict is **inconclusive**. This covers repair confirmation and a failure of non-inferiority. Verdicts, as computed by `score_syke.verdict`:
  - Non-inferiority comparisons (V2 minus IMG092; each Phase F glass-box model minus its twin): governing lower bound above -1.0 gives "non-inferior". Otherwise the verdict is "worse" if at least 3 of 4 per-class differences are negative, else "inconclusive".
  - Superiority comparisons (V2 minus LIB-R4; each Phase F glass-box model minus V2): governing lower bound above 0 gives "better" (repair confirmed) if at least 3 of 4 per-class differences are positive, else "inconclusive". Governing upper bound below 0 gives "worse" if at least 3 of 4 are negative, else "inconclusive". Otherwise "no difference shown".
  - "Passes" means "non-inferior" or "better". If a class falls below 30 crops, the rule becomes at least 75% of the scored classes, rounded up.
- Descriptive, no pass/fail: LIB-R4 minus IMG092, V2 minus REF044, V2 minus LIB-R0, S1, the accuracy differences.
- **Kraft's 0.95** is quoted as context only. Their split (stratified 60/20/20 by class, paper section 2.2.1) was not published as files, indices or a seed, so it cannot be recovered. Their F1 is a weighted average, and their test set was padded 50/50 with unclassifiable images.
- No multiplicity adjustment. Every outcome is reported, whichever way it goes.

## 9. Procedure

1. Run 118 freezes the Phase F models and fills the `PHASE_F` table (and its paths in section 3).
2. The scoring run copies `score_syke.py`, `front117.py` and `libworker117.py` from run 117 into its own folder, unchanged except for the `PHASE_F` table, and writes `AMENDMENT.md` = this protocol plus the filled table and the date. Its `config.json` records the SHA-256 of all three scripts and the amendment.
3. Proof script (`hash ok 28 bad 0`, `compile ok`) and the run 108 `frozen.json` check, before and after.
4. After run 118: `score_syke.py --smoke-uto` again with the filled `PHASE_F` table and `SCORING_ENTRIES.md` (20 Utö 2021 crops from run 099 data; never SYKE 2022). This smoke test runs the real Phase F files, including the F1 second pass if F1 is listed, and `--selftest-f1` is repeated. Then `score_syke.py --full`, once. **The full pass needs the GPU**: the frozen Swin encoder and estimators are hard-wired to CUDA (RTX 4050). The pass waits for runs 116 and 118 and for the desktop session's go (run 119). The CPU copy of those functions in `cpu_shim117.py` is for smoke tests only and is never used by `--full`.
5. A crashed pass may be resumed from completed feature chunks, with unchanged code. No mapping, threshold, model or code path is changed after any SYKE 2022 number is seen. `--full` refuses to start if `metrics.json` exists.
6. Expected size: 17,652 crops (run 099 took about 37,000 crops in one GPU pass).

## 10. Closed open items (draft section 10)

| Item | Closed as |
|---|---|
| 1 Folder list, counts, layout | 50 folders, 63,074 images; layout `labeled_20201020/<folder>/<old class>_<n>.png`, not the Utö 2021 bin layout (`SYKE_MEMBERS.md`) |
| 2 Mapping | Section 4 and `SYKE2022_MAPPING.csv`, fixed before any decode |
| 3 Unclassifiable | No such folder; no open-set analysis |
| 4 Archive MD5; SMHI/SYKE copy | MD5 matches the download record; no local SMHI copy exists (run 051 streamed a different release) |
| 5 Overlap with Utö 2021 and SEA IFCB | 0 byte matches each. SEA IFCB is a resized copy of 31 classes (identical counts); irrelevant to leakage; no pHash, as decided |
| 6 Kraft's split | Not recoverable; 0.95 is context only (weighted F1, padded test set) |
| 7 Margin | Non-inferiority, -1.0 point macro-F1 |
| 8 Phase F in the same pass | Yes: F2 pair always, F1 pair only if it passes adoption |
| new: grouping | No sample ids (about 114 samples behind the set); image and file-index block bootstraps, the wider governs, intervals optimistic (section 7); accepted 8 December 2026 |
| new: verdict rule | Better/worse verdicts need the same sign in at least 3 of 4 per-class F1 differences, else inconclusive (section 8) |
| new: F1 front end | Second Swin pass in `score_syke.py`, gated by run 118 `SCORING_ENTRIES.md`; self-tested (section 3) |

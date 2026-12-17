# Run 125: fresh cross-site test of v3 and v3.1 on SYKE-plankton_IFCB_2025 (amendment, 11 December 2026)

Written before any image of the 2025 archive is decoded and before any prediction on it exists. Only the archive's file list (folder names, file names, member counts) and its byte hashes have been read.

**Authority.** On 11 December 2026 the author approved downloading SYKE-plankton_IFCB_2025 as the sprint's fresh test ("Yes, download it"), after the morning report proposed it together with a pre-registered v3.1.

## 1. Data

- **Source:** SYKE-plankton_IFCB_2025, Zenodo record 17601020 (DOI 10.5281/zenodo.17601020), published 13 November 2025, CC BY 4.0. One file, `Syke-plankton_IFCB_2025.zip`, 1,577,775,859 bytes, MD5 `badd9f0db1bd4d6584f8a6125fb11763` (Zenodo record). The download is stored read-only at `external_data/SYKE_IFCB_2025/`, and its MD5 is recomputed at the start of every stage.
- **MD5 at download:** `badd9f0db1bd4d6584f8a6125fb11763`, equal to the Zenodo record. The archive also contains `SYKE-plankton_IFCB_2025_classlist.txt` and a nested `SYKE-plankton_IFCB_2025_feat.zip` (precomputed features). Neither is read: all features are computed here from the images.
- **Status: fresh.** No model, threshold, offset or mapping in this project has seen this archive. But it is a Baltic SYKE IFCB collection (2016 to 2024), so it can contain copies of images already scored here: SYKE 2022 (spent, never rescored) and SYKE Utö 2021 (used three times, runs 099, 123, 124). Section 3 removes them.
- **What the run may not touch:** the Med reserved/sealed test, the run 097 folder (only hashed where a frozen.json lists it), SYKE 2022 images as test items, DAPlankton FlowCam, SEA IFCB and WHOI 2014. The SYKE 2022 and Utö 2021 archives are read for one purpose only: computing hashes for the overlap removal. Nothing is predicted on them, except the Utö 2021 pipeline-reproduction check in section 6 (data already scored in runs 099 and 123).

## 2. Class mapping

The run 099 rule, unchanged: a folder is mapped only where its taxon lies inside the definition of one Med class. Everything else is excluded: it is not scored and not used as a negative. A prediction of any Med class outside the mapped set counts as wrong.

The ten SYKE folders mapped in runs 099 and 117 keep their mapping. Every other folder of the 2025 archive is decided by the same rule in `MAPPING.csv` (folder, images, Med class, status, reason), written from the file list alone. Section 2.1 summarises it. Neither the mapping nor `MAPPING.csv` changes after any prediction exists.

The repository does not track CSV files, so `MAPPING.csv` stays out of git. Its SHA-256 at the time of this amendment is `7fdc5a18400aefb9e1f886f4d4359a350251f56a239187ee2ecfd3b20ac1c1e0`, and the hashes stage re-checks it.

### 2.1 Mapping table

Archive layout: `Syke-plankton_IFCB_2025_02/<folder>/D########T######_IFCB###_#####.png`. It has 152 folders and 71,606 PNG images. Every file name carries an IFCB bin id, from units IFCB114 (Utö) and IFCB167, and the bins date from 2016 to 2024. Counts in the table are before overlap removal.

| Med class | 2025 folders | Images |
|---|---|---:|
| Chaetoceros_spp | Chaetoceros_spp_chain (1,394), Chaetoceros_spp_chain2 (76), Chaetoceros_spp_single (217) | 1,687 |
| Pyramimonas_spp | Pyramimonas_spp | 392 |
| Cryptophyceae | Teleaulax_amphioxeia (2,361), Teleaulax_spp (749), Plagioselmis_prolonga (603), Cryptomonadales (559) | 4,272 |
| Centric_diatoms | Skeletonema_marinoi (4,480), Thalassiosira_levanderi (2,742), Cyclotella_choctawhatcheeana (126), Melosira_arctica (114), Melosira_arctica2 (20), Coscinodiscus_granii (2) | 7,484 |
| Thalassionema_spp | Thalassionema_nitzschioides | 2 |

The total is 13,837 images.

- **Thalassionema_spp** has fewer than 30 crops, so by the run 099 rule it is reported but kept out of the macro average.
- **Skeletonema and *T. levanderi*** stay in Centric_diatoms. This keeps continuity with runs 099 and 117. The full MedPlanktonSet taxonomy gives Skeletonema and *Thalassiosira* spp. their own classes outside the 15, so this mapping remains a judgment call, and S1 drops the class.
- **Excluded as ambiguous or outside the 15:**
  - `Thalassiosira_spp_chain` and `_single`: unresolved *Thalassiosira*. MedPlanktonSet has both a `Thalassiosira_spp` class outside the 15 and *T. gravida*.
  - `Cerataulina_pelagica`, `Dactyliosolen_fragilissimus`, `Guinardia_delicatula` and `Cylindrotheca_closterium`: each has its own MedPlanktonSet class outside the 15.
  - `Prorocentrum_cordatum`: a different species from *P. redfieldii*.
  - `Katablepharis_remigera`.
  - All other folders: see `MAPPING.csv`.

## 3. Overlap removal and cleaning (fixed now)

Applied in this order, with counts logged in `config.json`:

1. **Byte copies.** The MD5 of every 2025 image is compared with the MD5 of every image member of the SYKE 2022 archive (`external_data/SYKE_2022/phytoplankton_labeled.zip`) and the Utö 2021 archive (`external_data/SYKE_Uto2021/phytoplankton_Uto_2021_labeled.zip`). Any match is dropped.
2. **Pixel copies.** The same comparison on decoded content: SHA-256 of (height, width, grey `L` pixel bytes). This catches re-encoded copies. Any match is dropped. The 2025 images are decoded for this hash only; no feature or prediction is computed before the cohort is final.
3. **Same-sample siblings of Utö 2021.** Where 2025 file names carry an IFCB bin id (`D########T######_IFCB###`), every image from a bin in the run 099 Utö 2021 cohort is dropped, even when it is not a copy. SYKE 2022 file names carry no bin, so siblings of SYKE 2022 images cannot be found. Section 5 adds a sensitivity analysis for that.
4. **Duplicates inside the 2025 archive.** Run 099 rule: same bytes with the same label keeps the first path in sorted order; same bytes with conflicting labels (including an excluded folder) drops every copy.
5. **Load and measurement failures** are logged and dropped from every model. **Class eligibility:** a mapped class needs at least 30 cleaned crops to enter the macro average. There is no size filter.

The cohort produced by steps 1 to 5 is the **primary cohort**. It is written to `members.csv` before any feature is computed.

## 4. Models (all frozen, nothing fitted, tuned or calibrated here)

| Model | Source |
|---|---|
| **v3** | run 122 `v3_bundle.joblib` and estimators, offsets applied, via run 122 `predict_v3` |
| **v3.1** | the same bundle and estimators, offsets set to zero (pre-offset argmax), i.e. A0+A4+A6 |
| **IMG092+A6** | run 122 `image_head.joblib` on 8-view averaged Swin features |
| **LIB-R4 v2** | run 108 `models.joblib`, with the run 117 input builder |
| **IMG092** | run 092 `image_only.joblib` |

**v3.1 is pre-registered here as a candidate, and is labelled "selected after seeing results".** It was chosen because the Utö 2021 runs (123 and 124) showed the Med-tuned offsets costing −2.91 macro-F1 cross-site. Its definition is fixed now and is not changed after any SYKE 2025 number exists.

LIB-R4 (v1), REF044 and IMG090 are not scored: their only loaders live in the run 097 folder, which this run does not read.

## 5. Metric, comparisons and readings

- **Primary metric:** macro-F1 over the eligible mapped classes. Predictions outside them count as wrong.
- **Intervals.** If file names carry bin ids, this run uses the run 099 bin-paired bootstrap: `bootstrap_diff` in run 099 `run.py`, 2,000 draws, seed 42, groups = IFCB bin. If they do not, it uses the run 117 pair (image bootstrap and file-index block bootstrap), and the wider interval governs. The report states which was used.
- **Per-class sign rule (run 117 section 8).** A "better" or "worse" verdict also needs the per-class F1 difference to have the same sign in at least 3 of the 4 mapped classes. If a class drops out, the rule becomes at least 75% of the scored classes, rounded up. Otherwise the verdict is "inconclusive".

| # | Comparison | Question | Verdict rule |
|---|---|---|---|
| **P1** | v3.1 − LIB-R4 v2 | Does the sprint's transferable model beat the pre-sprint glass box cross-site? | "Better" if the lower bound is above 0 (sign rule). "Worse" if the upper bound is below 0 (sign rule). Otherwise "no difference shown". |
| **P2** | v3.1 − v3 | Do the Med-tuned offsets hurt on fresh cross-site data? | Same as P1. |
| P3 | v3 − LIB-R4 v2 | The sprint's Med model, cross-site. | Same as P1. |
| P4 | IMG092+A6 − IMG092 | The sprint's image head, cross-site. | Same as P1. |
| P5 | v3.1 − IMG092 | Glass box against the image-only head. | Non-inferior if the lower bound is above −1.0 point. |

**Decisions fixed now:**

- If **P2 is "better"**, v3.1 becomes the project's recommended model for sites other than the Med. v3 stays the Med model, because its offsets were chosen on Med cross-validation. Otherwise v3 stays the only sprint model, and v3.1 is reported as a diagnostic.
- If **P1 is "better"**, the sprint's gain is said to transfer cross-site. If it is "no difference shown" or "worse", the report says so plainly.
- No other comparison triggers any decision.

**Also reported (descriptive):**
- accuracy and balanced accuracy;
- ECE (15 bins) and Brier over the 15 classes;
- per-class F1 and recall;
- the share of predictions outside the mapped classes;
- the prediction distribution per source folder.

**Sensitivity analyses (descriptive):**
- **S1:** the 3 genus-level classes only, with `Centric_diatoms` dropped (run 099).
- **S2 (strict-fresh):** only images from bins dated 2020 or 2022 to 2024. That drops 2016 to 2019, the years behind SYKE 2022 (Utö 2017–2018 and ferrybox 2016 and 2019, per its info PDF), and 2021, the Utö 2021 year. S2 catches same-sample siblings of SYKE 2022 that section 3 cannot find.

## 6. Checks (a failure stops the run)

1. **Pipeline reproduction on Utö 2021.** The run 125 front end (Swin `x` and `x8`, direct measurements with the run 044 noise gate, library columns) and scoring code run on the first 512 crops of the run 099 cohort, in member order. The direct measurements and the gate must match the run 099 front cache with `allclose` at an absolute tolerance of 1e-6 and identical gate flags. Each of V3, V3_no_offsets, IMG092_A6 and LIB_R4_v2 must agree with run 123 `predictions.csv` on at least 99.5% of those crops.
2. **Coverage.** Every primary-cohort crop is predicted by every model. Each failure is counted.
3. **Hashes.**
   - The run 108 and run 122 `frozen.json` entries recompute.
   - The run 092 image head matches run 118.
   - The run 044 estimators match run 090.
   - The archive MD5 matches section 1.

   No earlier run file is edited.
4. **Bootstrap code.** The interval code reproduces run 099's stored `IMG092_vs_LIB_R4` comparison exactly on the run 099 data (as run 123 did).

## 7. Procedure

The stages run in this order: hashes, manifest and overlap (writes `members.csv` and `MAPPING.csv` statistics), check 1, features, score, verify.

- A crashed stage may resume from completed chunks, with unchanged code.
- No mapping, cohort rule, model or code path is changed after any SYKE 2025 prediction is seen.
- The score stage refuses to start if `metrics.json` exists.
- Compute limits: at most 2 CPU library workers beside the single GPU process. EBM fitting is not needed.

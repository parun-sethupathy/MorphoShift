# Run 120: DAPlankton FlowCam one-shot pass (dated amendment, 8 December 2026, 01:09 IST)

Written before any FlowCam feature file and before `metrics.json` exist in this folder. The desktop session reviewed `117_phase_d_prep/PROTOCOL_DAPLANKTON_FINAL.md` and accepted it as written, and gave the go for this pass on 8 December 2026 (the user delegated all project decisions while away). The protocol below is copied unchanged and is binding.

Scripts: `score_dap.py`, `front117.py` and `libworker117.py`, copied byte-identical from run 117 (SHA-256 in `config.json`). `cpu_shim117.py` is also copied unchanged, because the `--smoke-source` path imports it. It replaces the frozen CUDA functions in memory for the smoke test only; `--full` never imports it.

---


**FINAL, to be copied into the scoring run's AMENDMENT.md.** Written in run 117 (7 to 8 December 2026) from the run 113 draft `PROTOCOL_D_DAPLANKTON.md`. Every open item of the draft's section 9 is closed below, using the desktop session's decisions of 7 December 2026 (brief `research/phase_d_prep_brief.md`; the user delegated all decisions while away) and the member-list facts in `DAPLANKTON_MEMBERS.md`. No FlowCam image was decoded in run 117. The November 2026 prelock audit did decode all DAPlankton files to compute pHashes and sizes, but no FlowCam image has been scored or used to fit or select a model. The scoring run's amendment must carry a date and time older than its first FlowCam feature file and than its `metrics.json`. Nothing is left to decide.

## 1. Purpose and the one-shot rule

The DAPlankton LAB FlowCam reserve (17,808 crops) is the cross-instrument test. It is scored **once**, by the one pass declared here, and the result is reported whatever it shows. The roadmap sets no numeric target for it, and none is set here: the result is **descriptive, with no pass or fail** (decision 11).

## 2. Data (member-list facts, run 117)

- Read-only source `DAPlankton/DAPlankton`. The repaired manifest `MorphoShift_Master/prelock/data/manifest.csv` has SHA-256 `94ab64778877071bb4649804b4493c845f791df24abafce3f42de6dc9d64e795` (matches the record; `score_dap.py` re-checks it). All 111,924 files exist and match the manifest's byte SHA-256.
- Roles: CytoSense fitting 11,209 (`source_train`), CytoSense early stop 1,978, IFCB development 16,476, FlowCam reserve 17,808 (`reserved_test`); per-label counts in `DAPLANKTON_MEMBERS.md`.
- All images are 256 by 256 pixels, resized by the publisher. FlowCam images are RGB PNG; CytoSense images are grey JPEG.
- **No culture, sample or acquisition identifier** exists in the manifest or the file names, and no pixel scale is published.
- FlowCam bytes overlap nothing else: 0 matches with CytoSense, IFCB or SEA files. After the November split repair, no confirmed near-identical pair crosses roles.

## 3. Design

**Design 2 is the primary and only design.** The frozen Swin-T front end, the frozen run 044 estimators (zero-shot, as on ZooLake) and the frozen library code are kept. The heads and the residual (Ridge and PCA(4)) are refitted on the **CytoSense fitting crops** (11,209) in the 15 LAB labels, so no label mapping is needed, and the FlowCam reserve is scored once.

- CytoSense early-stop crops (1,978) are not used for fitting. They are scored once, as a source-side check: the reference point that tells how much of the FlowCam result is the instrument gap.
- IFCB development crops are neither used nor scored in this pass. Earlier development evidence on them already exists (master context section 3.2).
- **Design 1 is not run.** Only four LAB labels map cleanly to Med classes (`Melosira_arctica` to Centric_diatoms; `Teleaulax_acuta`, `Rhodomonas_salina` and `Rhinomonas_nottbecki` to Cryptophyceae), below the five that decision 7 requires.

## 4. Models (fitting recipes of runs 110 to 112, imported read-only)

| Tag | Recipe | Inputs | Interaction limits | Class weights |
|---|---|---|---|---|
| `V2` | LIB-R4 v2 | 23 estimated and direct inputs with FeretDiameter swapped for `qc_log_major_px`, 23 library columns, 4 residual PCs (50 columns) | run 105 allowed group pairs | inverse frequency (power 1) |
| `IMG` | image-only run 092 recipe | 386 Swin features (StandardScaler, logistic regression C=1, balanced) | n/a | balanced |
| `R4` | LIB-R4 | 23 estimated and direct inputs, 23 library columns, 4 residual PCs (50 columns) | none | power 1 |
| `LIB_D` | estimator-free | 7 direct inputs, 23 library columns, 4 residual PCs (34 columns) | run 105 allowed group pairs | power 1 |

EBM heads are clones of the run 096 LIB-R4 reference EBM settings with 3 interactions (`run111.fit_ebm`), and `run105.check_binning` is applied. Fill medians, the Ridge and the PCA are fitted on the CytoSense fitting crops only (`run110.build_inputs`). The G1 monotone step is off: the declared monotone pairs are Med classes, which do not exist here. **Phase F models are not scored on DAPlankton** (decision 8). Their changes are Med-trained estimator or backbone changes, and their heads would be refitted on the DAPlankton source anyway; SYKE 2022 is the Phase F confirmation set.

## 5. Instrument issues, declared

- **Pixel scale (decision 9):** the frozen recipe is kept unchanged. The pixel-unit inputs are the four Swin-estimated size inputs (Area, MinorAxisLength, FeretDiameter, estimated_biovolume, learned in IFCB pixels) and `qc_log_major_px` (V2 only). All DAPlankton crops were resized to 256 by 256 by the publisher, so these values do not mean the same physical size on any instrument. This is a known disadvantage of V2 and R4. **No no-size LIB-D variant is declared**: LIB-D already has no pixel-unit column (its library columns are ratios to the major axis, Fourier energy shares, counts and angles; its 7 direct inputs are texture and symmetry ratios), so such a variant would equal LIB-D.
- **Colour:** FlowCam images are converted to grey by the front end (`convert("L")`).
- **Cultures:** each label is one cultured strain per instrument. A per-label result cannot separate morphology from culture appearance, and that is said in the report.
- **Estimators:** the 15 estimated inputs carry IFCB feature names and were never validated on CytoSense or FlowCam.

## 6. Metrics and intervals

Macro-F1 over the 15 labels (primary), accuracy, balanced accuracy, ECE (15 bins), Brier score, per-label recall and F1, confusion matrix, Bray-Curtis on the label histogram, the library NaN rate and the noise-gated share on FlowCam, and the number of EBM terms. Intervals: a **paired image bootstrap**, 2,000 draws, seed 42, draws shared across models, 2.5% and 97.5% quantiles. **The group bootstrap of decision 10 is not run**, because the data carry no culture or sample identifier. The image interval treats cultured images as independent, which they are not, so it is too narrow; the report says so.

## 7. Questions reported (no pass or fail)

- **V2 minus IMG** (do named measurements and the frozen estimators keep up with the image-only head across instruments; after Phase C, a loss is expected).
- **V2 minus LIB_D** (the added value of the Swin-estimated inputs).
- Also reported: R4 minus IMG, LIB_D minus IMG, V2 minus R4, the CytoSense early-stop scores of all four models.
- A transfer claim is made only if the result supports it under the briefing's compatible-label requirement.

**Published context, quoted with its caveats** (Batrakhanov et al. 2024, arXiv 2402.05615 v1, Table 3, LAB, accuracy, 80/20 random splits, 5 repeats; adaptation uses unlabelled target images, so it is not like for like with a model that never sees FlowCam):
- The no-adaptation baseline is **38.5 (AlexNet) or 28.9 (ResNet-18)**, both averages over the six domain pairs. The two project notes each quoted one of them; both figures are correct for different backbones.
- Pairs with FlowCam as target: CytoSense to FlowCam 19.0 (AlexNet) and 6.3 (ResNet-18) without adaptation; 47.4 and 43.1 with Deep MEDA. IFCB to FlowCam: 31.7 and 13.8 without adaptation; 54.8 and 55.5 with Deep MEDA.
- The best LAB average is Deep MEDA, 67.0 (ResNet) or 64.7 (AlexNet).
- The comparable published figure for this design is CytoSense to FlowCam. The project reports macro-F1 as primary and accuracy alongside, so it can be compared with the published accuracies.

## 8. Ordering

DAPlankton is independent of SYKE 2022 in data, and no Phase F model is scored on it, so it can run before or after the SYKE 2022 pass. The roadmap order is SYKE 2022 first, after run 118.

## 9. Procedure

1. The scoring run copies `score_dap.py`, `front117.py` and `libworker117.py` from run 117 into its folder unchanged and writes `AMENDMENT.md` = this protocol plus the date. Its `config.json` records the SHA-256 of the scripts and the amendment.
2. Proof script (`hash ok 28 bad 0`, `compile ok`) and the run 108 `frozen.json` check, before and after.
3. `score_dap.py --smoke-source` (20 CytoSense fitting crops only). Then `score_dap.py --full`, once: features for the CytoSense fitting, CytoSense early-stop and FlowCam crops (FlowCam last), the four fits, then scoring. **The full pass needs the GPU** (the frozen Swin encoder and estimators are hard-wired to CUDA); `cpu_shim117.py` is for smoke tests only. EBM fits use the reference EBM's `n_jobs` (4) unless `SCORE_EBM_JOBS` is set.
4. It is resumable from completed feature chunks with unchanged code. No label, split, weight or setting is changed after the first FlowCam number. `--full` refuses to start if `metrics.json` exists.

## 10. Closed open items (draft section 9)

| Item | Closed as |
|---|---|
| 1 LAB labels, counts, Med mapping | 15 labels, counts in `DAPLANKTON_MEMBERS.md`; 4 map to 2 Med classes, so Design 1 is not run |
| 2 FlowCam metadata | No pixel scale, no culture or sample ids; all images 256x256 RGB PNG |
| 3 Paper's no-adaptation baseline | Both: 38.5 (AlexNet), 28.9 (ResNet-18), Table 3 averages |
| 4 Manifest intact | SHA-256 matches; 17,808 FlowCam files present and byte-verified |
| 5 Overlap of FlowCam with source and development | 0 byte matches; no confirmed near-identical pair crosses roles |
| 6 SEA IFCB vs SYKE | SEA IFCB is a resized copy of 31 SYKE 2022 classes (handled in the SYKE protocol) |
| 7 Pass criterion | None: descriptive |
| Draft section 3 choice | Design 2 primary and only |
| Draft section 4 pixel scale | Recipe kept, declared; no no-size variant (LIB-D has no pixel-unit column) |
| Draft section 5 groups | No identifiers; image bootstrap only |
| Draft section 7 Phase F | Not scored on DAPlankton |

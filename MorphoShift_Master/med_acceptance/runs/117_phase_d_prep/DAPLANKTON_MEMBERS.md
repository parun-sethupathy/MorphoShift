# DAPlankton: member-list check (run 117, 7 to 8 December 2026)

Script: `members_check.py`; output: `members_check.json`, `dap_lab_hashes.csv` (one row per LAB file: relative path, instrument, label, role, bytes, SHA-256, MD5).

## How no image was decoded

Every DAPlankton file (LAB and SEA, 111,924 files) was read as raw bytes and hashed with SHA-256 and MD5. No image library was imported (`decoder_modules_loaded: []` in `members_check.json`). Image width, height, colour mode and format below come from the repaired manifest written in November 2026 (`MorphoShift_Master/prelock/data/manifest.csv`), not from this run. That earlier prelock audit did decode every DAPlankton file, FlowCam included, to compute pHashes and sizes. No FlowCam image has ever been scored or used to fit or select a model. The smoke test of `score_dap.py` opened only 20 CytoSense fitting crops.

## Manifest

- `MorphoShift_Master/prelock/data/manifest.csv`, SHA-256 `94ab64778877071bb4649804b4493c845f791df24abafce3f42de6dc9d64e795`: matches the repaired manifest recorded in `read_me_master_context.md` section 3.2.
- 111,924 rows. Every listed file exists, and every file's bytes match the manifest SHA-256 and byte count (0 missing, 0 mismatches). No file on disk is missing from the manifest.
- Columns: `relpath, subset, instrument, label, bytes, sha256, width, height, mode, format, phash16, role`. **There is no culture, sample, date or acquisition identifier.** LAB file names are `<label><5-digit counter>` (for example `Aphanizomenon_flosaquae00001.png`), and the master context notes that the counters do not identify a specimen. The only grouping is the 19 confirmed near-identical CytoSense pairs of the split repair (`split_repair.json`), all inside the source data.
- No pixel scale is given in the manifest, the dataset `readme.md` or `DAPlankton-metadata.json`. **Every DAPlankton image is stored at 256 by 256 pixels** (all 111,924), so the publisher already resized the crops, and the original pixel scale of each instrument is lost.

| Branch | Role | Files | Mode / format |
|---|---|---:|---|
| LAB CytoSense | source_train (fitting) | 11,209 | L, JPEG, 256x256 |
| LAB CytoSense | source_early_stop | 1,978 | L, JPEG, 256x256 |
| LAB IFCB | development | 16,476 | L, PNG, 256x256 |
| **LAB FlowCam** | **reserved_test** | **17,808** | **RGB, PNG, 256x256** |
| SEA CytoSense | deferred_sea | 12,831 | L, JPEG, 256x256 |
| SEA IFCB | deferred_sea | 51,622 | L, PNG, 256x256 |

## LAB labels and counts per instrument and role

| Label | CS fitting | CS early stop | IFCB development | FlowCam reserve |
|---|---:|---:|---:|---:|
| Aphanizomenon_flosaquae | 787 | 139 | 1,088 | 1,138 |
| Apocalathium_malmogiense | 796 | 140 | 1,003 | 1,647 |
| Chrysotila_roscoffensis | 596 | 105 | 1,064 | 453 |
| Diatoma_tenuis | 733 | 129 | 1,376 | 939 |
| Gymnodinium_corollarium | 695 | 123 | 1,072 | 2,618 |
| Kryptoperidium_foliaceum | 1,092 | 193 | 1,075 | 1,030 |
| Levanderina_fissa | 740 | 130 | 1,001 | 867 |
| Melosira_arctica | 517 | 91 | 1,002 | 826 |
| Nephroselmis_pyriformis | 702 | 124 | 1,326 | 286 |
| Peridiniella_catenata | 643 | 114 | 1,250 | 585 |
| Pseudopedinella_sp | 925 | 163 | 1,018 | 1,849 |
| Rhinomonas_nottbecki | 881 | 156 | 1,001 | 1,394 |
| Rhodomonas_salina | 745 | 132 | 1,149 | 2,232 |
| Teleaulax_acuta | 648 | 114 | 1,011 | 486 |
| Tetraselmis_sp | 709 | 125 | 1,040 | 1,458 |
| **Total** | **11,209** | **1,978** | **16,476** | **17,808** |

The FlowCam class mix differs from the source (from 286 Nephroselmis to 2,618 Gymnodinium), so FlowCam accuracy is weighted towards a few labels; macro-F1 is the primary metric for that reason.

## Which LAB labels map to Med classes (for Design 1)

By the run 099 rule (the taxon lies inside one Med class definition):
- `Melosira_arctica` -> `Centric_diatoms`.
- `Teleaulax_acuta`, `Rhodomonas_salina`, `Rhinomonas_nottbecki` -> `Cryptophyceae` (all cryptophytes).
- No Med counterpart: `Aphanizomenon_flosaquae` (cyanobacterium); `Apocalathium_malmogiense`, `Gymnodinium_corollarium`, `Kryptoperidium_foliaceum`, `Levanderina_fissa`, `Peridiniella_catenata` (dinoflagellates other than Scrippsiella); `Chrysotila_roscoffensis` (haptophyte); `Diatoma_tenuis` (pennate diatom); `Nephroselmis_pyriformis` and `Tetraselmis_sp` (green flagellates outside *Pyramimonas*); `Pseudopedinella_sp` (chrysophyte).

That makes four labels mapping into only two Med classes, below the five clean labels that decision 7 requires. **Design 1 is not run.**

## Byte-hash overlap

- FlowCam reserve: 17,808 distinct SHA-256 values, no duplicates inside the reserve, and **0 files share bytes with any CytoSense, IFCB or SEA file**.
- Across all 111,924 DAPlankton files, every SHA-256 is unique (also in the November manifest).
- Limits: bytes can only catch exact copies. FlowCam images are a different instrument, so content copies across instruments are not expected, but this check cannot exclude near-copies. The November prelock audit (`prelock/data/duplicate_audit.md`) pHash-screened all roles, visually reviewed all 37 cross-role candidates and confirmed 19 same-capture pairs. After the split repair, no confirmed pair crosses roles, so none links the FlowCam reserve to the source or development data.
- SEA IFCB is a 256 by 256 re-encoded copy of 31 SYKE 2022 classes, with identical per-class counts (details in `SYKE_MEMBERS.md`). This matters for SYKE 2022 and SEA, not for the FlowCam reserve.

## What this means for the protocol

- Groups: none in the data, so the group bootstrap of decision 10 cannot be run. Image bootstrap only, with the caveat that cultured images of one label share a culture.
- Pixel scale: the frozen recipe is kept. Its only pixel-unit inputs are the Swin-estimated size measurements (Area, MinorAxisLength, FeretDiameter, estimated_biovolume, trained on IFCB pixels) and `qc_log_major_px` (LIB-R4 v2). Since DAPlankton resized everything to 256 by 256, these values do not mean the same size on any of the three instruments. This is declared as a known disadvantage.
- LIB-D uses no pixel-unit column: its library columns are ratios to the major axis, Fourier-descriptor energy shares, counts and angles, and its 7 direct inputs are texture and symmetry ratios. A "no-size LIB-D" variant would equal LIB-D, so none is declared.
- FlowCam images are colour; the front end converts them to grey (`convert("L")`), as for ZooLake.

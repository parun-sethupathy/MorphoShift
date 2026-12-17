# SYKE 2022: member-list check (run 117, 7 to 8 December 2026)

Script: `members_check.py`; output: `members_check.json`, `syke2022_members.csv` (one row per archive file: member, folder, file, bytes, MD5, SHA-256), `syke2022_overlap_drop.csv`, `SYKE2022_MAPPING.csv`.

## How no image was decoded

The archive was read with `zipfile` only. For each member, the script read the stored file bytes and hashed them. A second pass read the PNG chunk headers (`IHDR` width, height, bit depth, colour type; the chunk type list; the `tIME` chunk) by byte offset, which needs no decompression of `IDAT`. PIL, OpenCV, torch and imageio were never imported; `members_check.py` asserts this at the end (`decoder_modules_loaded: []`). The one non-image member, `SYKE_plankton_IFCB_2022_info.pdf`, was copied to the session scratch folder and its text read with `pdftotext`. Its embedded example images were not rendered.

## Archive

- `external_data/SYKE_2022/phytoplankton_labeled.zip`, 508,905,214 bytes, MD5 `7fadc894fa922a4e770937c9fb2ac08e`, which equals the MD5 recorded at download (`research/literature/datasets_survey.md`, item 4). The Utö 2021 archive was re-checked too (MD5 `aaafe8b377ff8a8516ca65858c32440b`, matches).
- 63,126 entries: 51 directories, 63,074 PNG files under `labeled_20201020/<folder>/`, and the info PDF at the top level.
- 50 class folders, as published. **There is no `Unclassifiable` folder**, unlike Utö 2021. The open-set item of the draft protocol therefore lapses.
- All PNGs are 8-bit greyscale (colour type 0), with native IFCB crop sizes: median 136 by 58 pixels, smallest 56 by 18, largest 1,359 by 522. None is 256 by 256.
- No two files have identical bytes (0 duplicate groups).

## Layout, and the missing sample identifiers

File names are `<old class name>_<n>.png` (for example `Cryptophyceae_drop_17.png`), not `D########T######_IFCB###_#####.png` as in Utö 2021. **No file name carries an IFCB sample bin, date or instrument.** The only time stamps are from export: every PNG `tIME` chunk reads 25 June 2020, and every zip entry is dated 26 June 2020, except the 1,595 files of the two Chaetoceros folders, dated 8 October 2020 (apparently re-sorted later). There are no PNG text chunks.

According to the info PDF, the images come from 2017 to 2018 at the Utö station (62 samples) and from 2016 and 2019 ferrybox samples run in the laboratory (52 samples), labelled by taxonomists. So about 114 samples lie behind the set, but the archive does not say which image came from which sample. **The bin bootstrap of the draft protocol cannot be run.** The final protocol uses a paired image bootstrap and states why (see `PROTOCOL_SYKE2022_FINAL.md`, section 7). The file-name prefixes keep some old class names (the PDF says so), for example `Chaetoceros_similis` (46 files) inside `Chaetoceros_sp_single`.

This is a curated labelled set, assembled for classifier training (Kraft et al. 2022 split it 60/20/20 for their CNN), not a run of whole natural samples. Its class mix reflects what the taxonomists collected, not natural abundance. Utö 2021, by contrast, is 59 whole weekly samples.

## Folders and counts

| Folder | Images | Folder | Images |
|---|---:|---|---:|
| Amylax_triacantha | 19 | Gymnodinium_like | 158 |
| Aphanizomenon_flosaquae | 6,989 | Heterocapsa_rotundata | 614 |
| Aphanothece_paralleliformis | 29 | Heterocapsa_triquetra | 3,276 |
| Beads | 125 | Heterocyte | 263 |
| Centrales_sp | 480 | Katablepharis_remigera | 54 |
| Ceratoneis_closterium | 45 | Licmophora_sp | 74 |
| Chaetoceros_sp | 1,382 | Melosira_arctica | 43 |
| Chaetoceros_sp_single | 213 | Merismopedia_sp | 98 |
| Chlorococcales | 95 | Mesodinium_rubrum | 1,132 |
| Chroococcales | 142 | Monoraphidium_contortum | 327 |
| Chroococcus_small | 827 | Nitzschia_paleacea | 65 |
| Ciliata | 243 | Nodularia_spumigena | 169 |
| Cryptomonadales | 713 | Oocystis_sp | 842 |
| Cryptophyceae-Teleaulax | 6,830 | Oscillatoriales | 4,440 |
| Cyclotella_choctawhatcheeana | 102 | Pauliella_taeniata | 119 |
| Cymbomonas_tetramitiformis | 199 | Pennales_sp_thick | 210 |
| Dinophyceae | 1,433 | Pennales_sp_thin | 781 |
| Dinophysis_acuminata | 217 | Peridiniella_catenata_chain | 193 |
| Dolichospermum-Anabaenopsis | 12,280 | Peridiniella_catenata_single | 899 |
| Dolichospermum-Anabaenopsis-coiled | 2,504 | Prorocentrum_cordatum | 276 |
| Euglenophyceae | 102 | Pseudopedinella_sp | 379 |
| Eutreptiella_sp | 2,247 | Pyramimonas_sp | 1,224 |
| Gonyaulax_verior | 22 | Skeletonema_marinoi | 4,128 |
| Gymnodiniales | 69 | Snowella-Woronichinia | 2,950 |
| | | Thalassiosira_levanderi | 2,537 |
| | | Uroglenopsis_sp | 516 |

Compared with Utö 2021, SYKE 2022 has `Beads` and `Prorocentrum_cordatum` and lacks `Unclassifiable`. All ten folders mapped in run 099 are present.

## Mapping to Med classes (run 099 rule, fixed before any decode)

Full table with a reason per folder: `SYKE2022_MAPPING.csv`. Mapped folders:

| SYKE folder | Images | Med class |
|---|---:|---|
| Chaetoceros_sp | 1,382 | Chaetoceros_spp |
| Chaetoceros_sp_single | 213 | Chaetoceros_spp |
| Pyramimonas_sp | 1,224 | Pyramimonas_spp |
| Cryptophyceae-Teleaulax | 6,830 | Cryptophyceae |
| Cryptomonadales | 713 | Cryptophyceae |
| Centrales_sp | 480 | Centric_diatoms |
| Skeletonema_marinoi | 4,128 | Centric_diatoms |
| Thalassiosira_levanderi | 2,537 | Centric_diatoms |
| Cyclotella_choctawhatcheeana | 102 | Centric_diatoms |
| Melosira_arctica | 43 | Centric_diatoms |

Per Med class: Chaetoceros_spp 1,595; Pyramimonas_spp 1,224; Cryptophyceae 7,543; Centric_diatoms 7,290; total 17,652 of 63,074 images, 4 Med classes, all above the 30-crop rule. `Prorocentrum_cordatum` is **not** mapped: the only Med Prorocentrum class is *P. redfieldii*, a different species (the same reasoning that keeps *T. levanderi* out of `Thalassiosira_gravida`). `Beads` are calibration particles. The other 38 folders have no Med counterpart (cyanobacteria, dinoflagellates other than Scrippsiella, pennate diatoms, euglenophytes, chrysophytes, chlorophytes and prasinophytes outside *Pyramimonas*, the katablepharid, ciliates, heterocytes).

## Overlap with other data held

- **Utö 2021:** 0 SYKE 2022 files share bytes (MD5) with any of the 151,235 Utö 2021 files (run 099 `members.csv`); 0 shared file names; 0 shared bins. The years differ (2016 to 2019 against 2021).
- **DAPlankton (all 111,924 files, including SEA IFCB):** 0 byte matches.
- **But DAPlankton SEA IFCB is a re-encoded copy of 31 SYKE 2022 classes.** The 31 SEA IFCB labels match 31 SYKE 2022 folder names, and every one of the 31 has exactly the same image count (for example Dolichospermum_Anabaenopsis 12,280, Aphanizomenon_flosaquae 6,989, Cryptophyceae_Teleaulax 6,830, Chaetoceros_sp 1,382, Pyramimonas_sp 1,224; 51,622 in total). The byte check cannot see this, because DAPlankton stored every image at 256 by 256 pixels while SYKE 2022 keeps native sizes. The decision for this run was "byte-hash overlap, no pHash", so no image-content match was attempted.
  - Effect on SYKE 2022 hygiene: none for the models in the pass. No DAPlankton SEA image was ever used to fit or select a model; the DAPlankton work used LAB CytoSense and IFCB only (29,663 crops, `read_me_master_context.md` section 3.2). The overlap drop list `syke2022_overlap_drop.csv` is therefore empty.
  - Effect on DAPlankton SEA: once SYKE 2022 is scored, SEA IFCB is no longer an independent test (it holds the same images). SEA stays a deferred task in any case.
  - Of the four mapped SYKE classes, the SEA copy holds Chaetoceros_sp, Chaetoceros_sp_single, Pyramimonas_sp, Cryptophyceae-Teleaulax, Cryptomonadales, Centrales_sp, Skeletonema_marinoi and Cyclotella_choctawhatcheeana, but not Thalassiosira_levanderi or Melosira_arctica.
- **SMHI/SYKE "partial copy":** no such copy is stored under `external_data/`. Run 051 streamed the SMHI release (Swedish IFCB, DOI 10.17044/scilifelab.25883455) without keeping it, so no local overlap check is possible. That release is from a different institute and instrument, and its overlap with SYKE 2022 was never likely.

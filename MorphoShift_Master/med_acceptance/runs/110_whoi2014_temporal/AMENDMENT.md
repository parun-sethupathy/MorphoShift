# Run 110 - dated amendment: plankton-only WHOI 2014 temporal benchmark (LIB-R4 v2 against image-only)

**Date:** 6 December 2026.

**Status:** written before any 2014 image is decoded. Before this document existed, only these were done: member lists and byte hashes (MD5, SHA-256) of both WHOI zips, the training-only timing pilot (3,510 crops from the 2006-2013 training pool, no 2014 image), and reading of earlier run code. Run 100 had already scored frozen Med models zero-shot on six mapped classes of the 2014 year; **nothing here was tuned on 2014**, and no 2014 score of any model of this run exists.

**Basis:** `runs/109_phase_c_protocols/PROTOCOL_WHOI2014.md` (SHA-256 `3420c82548f736d49b5bfd38c51abbd7dfdba408a8fc4f789f860cb4a1486230`), with the decisions of the desktop session of 6 December 2026 settling its section 10.

## 1. Data

- Train pool: `external_data/WHOI_Kaggle_all/whoi_plankton_kaggle_v2.zip`, SHA-256 `9ae1c3a003c46bc3dfe88d0cb496d520b15d3f85d9a0b11dde9446603099287b`, years 2006 to 2013 only (458,635 PNG).
- Test: `external_data/WHOI_Kaggle_2014/whoi_plankton_2014_kaggle.zip`, SHA-256 `4c7b540d91213a54ee3ce915d89187b00fd47d3c9b1959047e971aae8ec85f39`, all 2014 members (329,832 PNG). Both zips read in place, never extracted. The 2014 images inside the all-years zip are not used.
- Labels are the folder names. Group for the day metrics: day of year from the file name (`IFCBn_YYYY_DDD_HHMMSS_ROI.png`); bin = `IFCBn_YYYY_DDD_HHMMSS`.
- **Plankton-only (decision 1):** `mix` and `detritus` are excluded from training and test (302,502 test members excluded). The benchmark is called "plankton-only WHOI 2014". Every comparison with the published 0.27 / 0.42 / 90.8% is **indicative**, because the published runs used 70 classes, `mix` counted, a random 20% of all pre-2014 ROIs (about 650,000), recorded 229 features for the RF, and an unpublished absent-class rule for the daily F1.
- Instruments: both IFCB1 and IFCB5 (decision 7); IFCB1-only and IFCB5-only are descriptive sensitivities.

## 2. Cleaning (done and counted before this amendment, names and bytes only)

1. MD5 of every PNG member. Training: same hash and same folder keep the first path in sorted order, different folders drop every copy (2 conflict groups, 4 training members dropped; 0 same-label groups). A training image whose bytes occur anywhere in the 2014 zip is dropped from training (0). Test: same label keep the first (1 group, 1 image dropped); a plankton image sharing bytes with another folder (including `mix`/`detritus`) drops all plankton copies (0 groups).
2. Unreadable files or failed measurements: logged and dropped from every model (count reported).
3. No size filter, no pHash step.
4. Test after cleaning: 27,329 plankton images in 92 folders.

## 3. Class set (frozen here)

Scored classes = folders with at least 30 training images after cleaning and at least one cleaned 2014 test image: **78 classes**. The heads are trained on exactly these 78 classes, so every prediction lies in the scored set. 2014 plankton folders outside the set (14 folders, 4,941 images) are **not scored**; their prediction distribution is reported descriptively (decision 8).

| Unseen 2014 folder (not scored) | images |
|---|---:|
| Akashiwo | 1 |
| Ciliate_mix | 1,074 |
| Cochlodinium | 4 |
| Didinium_sp | 7 |
| Euplotes_sp | 3 |
| G_delicatula_detritus | 1 |
| Parvicorbicula_socialis | 58 |
| Strombidium_capitatum | 1 |
| bad | 10 |
| bead | 17 |
| mix_elongated | 3,528 |
| other_interaction | 211 |
| pollen | 4 |
| spore | 22 |

**Training counts per class (after cleaning), the capped pool, and test counts:**

| class | train after dedup | train pool (cap 2,000) | 2014 test |
|---|---:|---:|---:|
| Amphidinium_sp | 144 | 144 | 66 |
| Asterionellopsis | 1,725 | 1,725 | 128 |
| Cerataulina | 21,274 | 2,000 | 412 |
| Cerataulina_flagellate | 137 | 137 | 5 |
| Ceratium | 778 | 778 | 6 |
| Chaetoceros | 45,086 | 2,000 | 1,871 |
| Chaetoceros_didymus | 491 | 491 | 11 |
| Chaetoceros_didymus_flagellate | 1,426 | 1,426 | 1 |
| Chaetoceros_flagellate | 145 | 145 | 4 |
| Chaetoceros_other | 267 | 267 | 9 |
| Chaetoceros_pennate | 964 | 964 | 6 |
| Chrysochromulina | 467 | 467 | 48 |
| Corethron | 5,939 | 2,000 | 447 |
| Coscinodiscus | 694 | 694 | 17 |
| Cylindrotheca | 18,487 | 2,000 | 2,345 |
| DactFragCerataul | 5,731 | 2,000 | 175 |
| Dactyliosolen | 12,488 | 2,000 | 532 |
| Delphineis | 346 | 346 | 55 |
| Dictyocha | 2,297 | 2,000 | 61 |
| Dinobryon | 6,955 | 2,000 | 588 |
| Dinophysis | 344 | 344 | 13 |
| Ditylum | 4,944 | 2,000 | 217 |
| Ditylum_parasite | 236 | 236 | 22 |
| Emiliania_huxleyi | 140 | 140 | 8 |
| Ephemera | 610 | 610 | 23 |
| Eucampia | 2,147 | 2,000 | 44 |
| Euglena | 745 | 745 | 19 |
| G_delicatula_external_parasite | 424 | 424 | 9 |
| G_delicatula_parasite | 2,908 | 2,000 | 57 |
| Guinardia_delicatula | 37,319 | 2,000 | 949 |
| Guinardia_flaccida | 1,247 | 1,247 | 43 |
| Guinardia_striata | 2,787 | 2,000 | 447 |
| Gyrodinium | 619 | 619 | 58 |
| Heterocapsa_triquetra | 1,346 | 1,346 | 67 |
| Katodinium_or_Torodinium | 364 | 364 | 31 |
| Laboea_strobila | 1,461 | 1,461 | 9 |
| Lauderia | 294 | 294 | 1 |
| Leegaardiella_ovalis | 242 | 242 | 3 |
| Leptocylindrus | 121,443 | 2,000 | 4,246 |
| Leptocylindrus_mediterraneus | 361 | 361 | 31 |
| Licmophora | 299 | 299 | 14 |
| Mesodinium_sp | 3,357 | 2,000 | 107 |
| Odontella | 83 | 83 | 3 |
| Paralia | 653 | 653 | 13 |
| Phaeocystis | 2,323 | 2,000 | 65 |
| Pleuronema_sp | 104 | 104 | 11 |
| Pleurosigma | 2,167 | 2,000 | 100 |
| Prorocentrum | 3,843 | 2,000 | 168 |
| Proterythropsis_sp | 591 | 591 | 74 |
| Protoperidinium | 75 | 75 | 3 |
| Pseudochattonella_farcimen | 212 | 212 | 71 |
| Pseudonitzschia | 3,729 | 2,000 | 577 |
| Pyramimonas_longicauda | 595 | 595 | 21 |
| Rhizosolenia | 38,433 | 2,000 | 2,199 |
| Skeletonema | 17,111 | 2,000 | 342 |
| Stephanopyxis | 54 | 54 | 3 |
| Strobilidium_morphotype1 | 242 | 242 | 8 |
| Strombidium_conicum | 85 | 85 | 2 |
| Strombidium_inclinatum | 216 | 216 | 6 |
| Strombidium_morphotype1 | 679 | 679 | 47 |
| Strombidium_morphotype2 | 299 | 299 | 12 |
| Strombidium_oculatum | 143 | 143 | 9 |
| Thalassionema | 5,604 | 2,000 | 35 |
| Thalassiosira | 12,475 | 2,000 | 664 |
| Thalassiosira_dirty | 1,992 | 1,992 | 190 |
| Tintinnid | 2,806 | 2,000 | 68 |
| Tontonia_gracillima | 350 | 350 | 11 |
| amoeba | 148 | 148 | 71 |
| clusterflagellate | 283 | 283 | 7 |
| diatom_flagellate | 704 | 704 | 24 |
| dino30 | 43,902 | 2,000 | 3,816 |
| dino_large1 | 175 | 175 | 5 |
| flagellate_sp3 | 1,728 | 1,728 | 177 |
| kiteflagellates | 521 | 521 | 4 |
| pennate | 4,982 | 2,000 | 330 |
| pennate_morphotype1 | 220 | 220 | 18 |
| pennates_on_diatoms | 827 | 827 | 24 |
| zooplankton | 58 | 58 | 5 |
| **total** | 457,890 | 79,353 | 22,388 |

## 4. Training cap and pilot (decision 2)

Per-class cap **2,000**, `pandas.DataFrame.sample(random_state=42)` per class on the cleaned training rows sorted by member path: 79,353 training images. The 5,000-cap sensitivity runs only if the primary finishes inside the budget and is labelled a sensitivity.

Pilot (`pilot.json`, training images only, 78 classes): EBM fit with the v2 settings took 40.3 s on 1,170 rows and 73.9 s on 3,510 rows (exponent about 0.6, extrapolated with a floor of 1.0, i.e. linear in rows): about 0.46 h per EBM fit at 79,353 rows; logistic regression 1.4 s on 3,510 rows. Front end plus library: the first pilot pass (chunks 2 to 7 of the log) ran 3,000 crops in about 109 s, 0.036 s per crop on this machine; the stored pilot.json `seconds_per_crop_features` (0.0034) is wrong because its figure comes from the second, cached pass. Using the conservative run 100 figure of 0.1 s per crop: features (79,353 + 27,329) x 0.1 s = 3.0 h, three EBM fits 1.4 h, logistic regression 0.01 h: **projected total about 4.4 h, below the 6 h rule**, so the cap stays at 2,000 (at the measured 0.036 s the total is about 2.5 h).

## 5. Models and what is refitted (decisions 3, 4, 6)

Frozen and unchanged: Swin-T backbone, run 044 regressors (16 estimates, via `prior.forecast`), the 7 direct measurements, `library.py`, `frozen.json` files of runs 097 and 108 (checked at the start of every chain run). Refitted on the 79,353 training pool: library fill medians; Ridge(alpha=1) from the named inputs to the Swin features and PCA(4, random_state=42) of the residual; the class heads. **Input policy (a): heads are trained and tested on estimates**, no recorded features, no feature download. EBM settings are cloned from the frozen LIB-R4 head (3 interactions, learning rate 0.015, max_bins 1024, min_samples_leaf 4, smoothing_rounds 75, outer_bags 1, random_state 42), inverse class-frequency sample weights, no tuning.

| Tag | Model | Inputs |
|---|---|---|
| **V2 (primary)** | LIB-R4 v2 recipe | 23 estimated/direct columns with FeretDiameter replaced by the measured `qc_log_major_px` (15 estimates + 7 direct + 1 replacement), 23 library columns, 4 residual PCs; interactions limited to the physically allowed group pairs (run 105 ALLOWED); **no monotone post-processing** |
| V2_G1 | descriptive variant | V2 head post-processed (no refit) with the 5 WHOI pairs below |
| R4 | LIB-R4 recipe (secondary) | 16 estimates + 7 direct, 23 library columns, 4 PCs, unrestricted 3 interactions |
| LIB_D | estimator-free (descriptive) | 7 direct + 23 library + 4 PCs, allowed pairs |
| **IMG (primary comparator)** | image-only | `StandardScaler` + `LogisticRegression(C=1, class_weight="balanced", max_iter=1000, random_state=42)` on the Swin features, the run 092 head recipe **without the noisy training views** (no noise archive exists for this pool); same pool and classes |

**G1 pairs for V2_G1 (decision 4):** `Chaetoceros` skel_end_pts increasing and Solidity decreasing; `Leptocylindrus` Eccentricity increasing; `Rhizosolenia` Eccentricity increasing; `Pyramimonas_longicauda` FeretDiameter decreasing (applied to the `qc_log_major_px` column that replaces it). Post-processing is run 105's weighted isotonic regression over the main-effect bins. A pair whose term is absent from the fitted model is skipped and reported.

## 6. Metrics and decision rules (decisions 5, 7)

- **Daily F1 (per class per day, unweighted mean over classes, then mean over days):** D1 (primary) averages over classes with a true or a predicted image that day; D2 over classes with a true image; D3 over all 78 classes with zero where undefined. A paired-difference claim needs the same sign under D1 and D2.
- Also: pooled macro-F1 (78 classes, zero where undefined), accuracy, balanced accuracy (mean recall over classes with support), ECE (15 bins, top label, `evaluate.calibration`), multiclass Brier, Bray-Curtis (sum |predicted - true| / sum(predicted + true) over class counts) per day (mean over days) and pooled, per-class F1 and recall, residual share and term count for the EBM models, library NaN rate, noise-gated share, unseen-folder prediction distributions.
- **Bootstrap:** days resampled with replacement (primary), 2,000 draws, seed 42, shared across models; secondary two-stage bootstrap (days, then bins inside each day), 1,000 draws, seed 43. Primary paired comparison: **V2 minus IMG** on D1 (with D2, D3, pooled macro-F1, accuracy reported). Other pairs: V2-R4, V2_G1-V2, R4-IMG, LIB_D-IMG, V2-LIB_D (descriptive, no multiplicity adjustment). Published constants (0.27, 0.42, 90.8%, 92.8%, 93.8%) are quoted without sampling error.
- **Roadmap success (section 5):** V2 mean daily macro-F1 (D1) at least 0.42, with the lower day-bootstrap bound above 0.27 as the minimum claim. Kill rule (roadmap W5): not beating 0.27 here together with not beating 0.768 on ZooLake narrows the claim to "first glass-box IFCB classifier with cross-site evidence". Superiority over image-only is reported, not required. The result is reported whatever it shows.

## 7. No change after the first 2014 number

No class set, cap, threshold, hyperparameter or setting changes once any 2014 score exists; nothing is selected on 2014. Code bug fixes before the first 2014 chunk are allowed; the SHA-256 of `run.py`, `chain110.py` and `libworker110.py` is written into `config.json` when the chain starts. A day-grouped sanity CV by year on the training pool is optional and descriptive only.

## 8. Known deviations from the published protocol (all reported)

Different training pool and class set (78 classes, no `mix`, no `detritus`), cap 2,000 per class, estimates instead of recorded features, daily-F1 rule D1 chosen because the paper's is unpublished, image-only comparator without noisy views, 27 labelled days from the Kaggle 2014 mirror.

## 9. Files

`run.py`, `chain110.py`, `libworker110.py`, `make_tables.py`, `protocol.json`, `pilot.json`, `work/` (cohort files, features, models), then `metrics.json`, `predictions.csv`, `config.json`, `REPORT.md`, `run_log.txt`.

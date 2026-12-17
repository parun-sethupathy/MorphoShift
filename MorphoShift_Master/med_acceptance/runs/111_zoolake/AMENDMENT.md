# Run 111 - dated amendment: ZooLake (in distribution) and ZooLake2 (in distribution and 10 out-of-dataset cells)

**Date:** 6 December 2026, written before any ZooLake or ZooLake2 test or OOD image was decoded.

**Status:** binding from here. What was done before this document: SHA-256 of the three zips (matching the Eawag record, `external_data/ZooLake_PROVENANCE.md`); member names and MD5 of every JPEG (bytes hashed, no pixels decoded for scoring); extraction of the official splits; the timing pilot on 600 **training** crops of ZooLake2.0 (`pilot.json`). No test or OOD image was decoded, and no model has been fitted.

**Basis:** `runs/109_phase_c_protocols/PROTOCOL_ZOOLAKE.md` (SHA-256 `05c61b4279cbaf99d7c9121433a8e6727b083a7b839429a45e5b8f2d8bfe7a37`), with the decisions of the desktop session of 6 December 2026 (`research/phase_c_step3_brief.md`). Code: `run111.py` (SHA-256 recorded in `config.json`), with the run 110 front end imported unchanged and read-only (`runs/110_whoi2014_temporal/run.py`, `libworker110.py`) and the run 108/105 code paths for the LIB-R4 v2 recipe.

## 1. Data

| File | SHA-256 |
|---|---|
| `external_data/ZooLake/data.zip` | `ce038e19af73dd5aff0beb9ed0dc012bb0314efeb341337667b62d1e1c383d4f` |
| `external_data/ZooLake2/ZooLake2.zip` | `beea09a012053bda3748a9619357be5385ec2c3c14f32070b73d2a32ba75fd72` |
| `external_data/ZooLake2/OOD_data.zip` | `dc3e1cfbde0fb2aa2163d4fc2074991ac4f4864658f1aad1f1f936b8c6b435d5` |

The Eawag records state no licence: research evaluation only, cited, nothing redistributed. Zips are read in place; nothing is extracted. Camera: Dual Scripps Plankton Camera in Lake Greifensee, not an IFCB; the images are colour, the frozen front end converts to grey (a declared disadvantage, not changed).

## 2. Official splits and the third-party pickle

- **ZooLake:** the three official text files `train/val/test_filenames.txt`. Lines: 12,560 / 2,691 / 2,692 (total 17,943). Two file names occur in two lists (one train and test, one val and test) and one name twice in train; a file named in several lists is assigned to the evaluation list (test before val before train), and the 3 images named in no list are excluded. Assigned counts: **train 12,558, val 2,690, test 2,692**, unassigned 3. The validation split is **not used** (nothing is selected, so there is no use for it; it is not added to training either).
- **ZooLake2.0:** the file `Files_used_for_training_testing.pickle` is a list of three `pandas.Series` of file names (train, test, validation). It was **never loaded with `pickle.load` or `pandas.read_pickle`**. It was read with a `pickle.Unpickler` subclass whose `find_class` resolves only these names: `numpy.core.multiarray._reconstruct`, `numpy.ndarray`, `numpy.dtype`, `builtins.slice`, `pandas.core.indexes.base._new_Index` (replaced by an inert function), and `pandas.core.series.Series`, `pandas.core.internals.managers.SingleBlockManager`, `pandas.core.indexes.numeric.Int64Index` (replaced by inert stub classes that only store state). Anything else raises. Opcode scan beforehand (`pickletools.genops`): 8 `STACK_GLOBAL` calls, all of the names above; no other global. Result: **train 23,599, test 4,425, validation 1,475** (matches the README); the validation split is not used.
- **OOD:** 10 cells `OOD1` to `OOD10` as shipped, 9,522 images (1,000 each except OOD3 with 522). All OOD classes are among the 35 ZooLake2.0 classes.

## 3. Cleaning and duplicates

MD5 over all JPEG bytes. Inside each training split, each test split and the OOD set there are **no** duplicate images (same-label groups 0, conflicting groups 0), and no training image occurs in the matching test or OOD set (0 dropped), and ZooLake2.0 training and the OOD cells share no image. Rules, applied identically to every arm, stay declared: same label keep one by sorted path, conflicting labels drop all copies, a training image whose bytes occur in the matching test or OOD set is dropped from training. Cross-dataset overlap (descriptive, no consequence for the separate fits): all 12,558 ZooLake training images occur in ZooLake2.0; 2,183 ZooLake test images occur in the ZooLake2.0 **training** split, 379 in its test split and 129 in its validation split. The ZooLake and ZooLake2 evaluations are therefore not independent, and ZooLake2.0 results are not a cleaner estimate of ZooLake test performance. Each unique image is measured once (38,318 unique images over all sets) and its features are reused by every arm.

Day grouping: neither dataset publishes day groups for the in-distribution splits. Images from the same day are very likely in train and test (splits are class-stratified random). The ID scores are optimistic for every model alike; the day-level independence exists only for the OOD cells (one day per cell).

## 4. Class sets and counts

All classes as published, no merging, junk-like classes (`dirt`, `unknown`, `unknown_plankton`, `maybe_cyano`) kept. ZooLake: 35 classes (it has `brachionus`, which ZooLake2.0 lacks, and no `collotheca`). ZooLake2.0: 35 classes. Training counts after cleaning, ZooLake (12,558): min 7 (`chaoborus`), max 2,365 (`dinobryon`); ZooLake2.0 (23,599): min 11 (`chaoborus`), max 2,936 (`dinobryon`). Test counts: ZooLake min 1 (`hydra`), ZooLake2.0 min 2. Full per-class counts: `work/arms_stats.json` (written by the chain) and `metrics.json`.

## 5. Pilot and the cap rule (training images only)

200 training crops: 0.0816 s per crop for front end and library; the next 400: 0.1096 s (mean 12,901 pixels per image, smaller than IFCB crops, library NaN rate 0, no failures). EBM v2 fit on 600 rows: 9.7 s (scaling exponent set to the floor of 1.0). Projection with no cap (38,318 unique images, 5 EBM fits and 2 logistic fits per arm): features 1.17 h, fits 0.85 h, **total 2.0 h, under the 10 h rule**, so **no cap** on the ZooLake2.0 training split (`protocol.json`). The EBM time projection is a lower bound (few classes in the 300-row fit); the rule has more than 4 times headroom.

## 6. Models (each arm is fitted on its own official training split only)

- **Q1 (the model under test): LIB-R4 v2**, the run 108 recipe: Swin-T features; the 16 frozen run 044 estimates applied zero-shot, with `FeretDiameter` (schema index 4) replaced by the measured `qc_log_major_px` (so 15 estimated inputs; they carry IFCB feature names and were **never validated on this camera**); the 7 direct measurements; the 23 hash-locked library columns; Ridge(alpha 1) then PCA(4, seed 42) residual refitted on the training split; fill medians from the training split; EBM head cloned from the frozen LIB-R4 head (3 interactions, learning rate 0.015, max_bins 1024, min_samples_leaf 4, smoothing_rounds 75, outer_bags 1, random_state 42), interactions limited to run 105's allowed group pairs; inverse class-frequency weights (mean 1). 50 columns.
- **Q2 (library transfer): LIB-D**, estimator-free: the 7 direct measurements (`grid_edge_density`, `grid_edge_alignment`, `grid_repetition_strength`, `contrast_vertical_reflection_difference`, `contrast_horizontal_reflection_difference`, `contrast_half_turn_difference`, `contrast_quarter_turn_difference`), the 23 library columns (`efd_h2` to `sym_mirror_best_angle`, the run 096 bundle list) and 4 residual components; same EBM settings and allowed pairs. 34 columns. The 16 estimates and the Feret swap column are removed.
- **LIB-R4** (run 096 recipe, secondary): 16 estimates, 7 direct, 23 library, 4 residual, no swap, no pair restriction.
- **Image-only** (run 092 head recipe): `StandardScaler` and `LogisticRegression(C=1, class_weight="balanced", max_iter=1000, random_state=42)` on the Swin-T features. Primary paired comparator for Q1 and Q2.
- **Square-root sensitivity:** the same V2, LIB-D and image-only fits with weights proportional to `count^-0.5` (mean 1). Labelled a sensitivity.
- Heads are trained and tested on estimated features only. Option 3 (refitting estimators on ZooLake features) is not run.
- **G1 is off:** no monotone constraint is carried over (no ZooLake class has a counterpart of the declared marine pairs).

## 7. Metrics (all models, both arms)

Primary: **macro-F1** (mean of per-class F1 over the classes that have a true or a predicted image in the evaluated set; `macro_f1_all` over all 35 classes with zero where undefined is also stored), accuracy, balanced accuracy (mean recall over classes with a true image), ECE (15 bins) and Brier (run 097 `calibration`), per-class recall and F1. For OOD: **macro-OOD** (the metric per cell, then the mean over the 10 cells) and **micro-OOD** (the 10 cells merged), as Chen et al. define them; per-cell values; Bray-Curtis (sum of |predicted minus true count| over classes divided by the sum of predicted plus true counts) and NMAE (sum of |predicted minus true count| divided by the sum of true counts) per cell and averaged. These two formulas are my reading of Chen et al. Eq. 18 and 19, which were not re-read; they are used as defined here. Image counts, not probabilities, form the abundance vectors.

## 8. Bootstrap

- **ID (ZooLake test, ZooLake2.0 test):** paired image bootstrap, 2,000 draws, seed 42 (the same resampled images for every model).
- **OOD:** cluster bootstrap over the 10 cells (2,000 draws, seed 42; for macro-OOD the mean of the drawn cells' values, for micro-OOD the merged drawn cells), plus an image bootstrap inside each cell (2,000 draws, seed 44). Both are reported; with 10 clusters the intervals are wide and the cell bootstrap is the more honest one.
- Paired differences: V2 minus image-only, LIB-D minus image-only, V2 minus LIB-D, LIB-R4 minus image-only, and the square-root variants against the square-root image-only fit.

## 9. Success criteria and wording (fixed now)

- **ZooLake (ID), Q1:** target macro-F1 at least 0.86 with the lower image-bootstrap bound above 0.768 (the best-seed MLP; published context: mean 0.75 over four seeds, ensemble average 0.762, CNN ensemble accuracy 0.927). Minimum claim: lower bound above 0.768. Comparisons with published numbers are indicative (different front end, grayscale, official split with 3 unassigned files).
- **ZooLake2 OOD, Q1:** target macro-OOD F1 at least 0.61, no OOD image used for training or selection. **Comparison with BEsT (macro-OOD F1 0.610, micro-OOD 0.761, accuracy 0.829 / 0.832):** the Chen et al. 2024 section IV check could be read only through a secondary HTML copy (ar5iv); the PDF exceeded the fetch size. That copy states that all 10 cells were used for model, augmentation, rotation and ensemble choice, that the reported OOD numbers are therefore validation-like, and that section IV advises a retrain on all data with a test on new days. This is **unverified against the PDF** and is recorded as such. Our run uses no OOD data at all, so its OOD number is a cleaner test than the BEsT figure, and a pass is not a win over a clean competitor; a fail is a fail.
- **Kill rule (roadmap W5):** not beating 0.768 on ZooLake together with not beating 0.27 on WHOI 2014 (run 110: D1 0.288, lower bound 0.259) narrows the claim to "first glass-box IFCB classifier with cross-site evidence".
- **Q2:** reported as the cleaner test of the named-measurement claim; no pass threshold other than the same figures.
- The result is reported whatever it shows.

## 10. No-change rule and deviations

No class set, split, weight, setting or threshold changes after the first test or OOD number. Nothing is selected on test or OOD data. The validation splits are unused. Deviations from the brief: none planned. Known approximations: the ZooLake official lists contain 3 duplicate names and leave 3 images unassigned (handled above); Bray-Curtis and NMAE are used as defined in section 7.

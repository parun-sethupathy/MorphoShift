# Run 112 - dated amendment: exact WHOI22 (Sosik & Olson 2007 supplement split), Track A

**Date:** 6 December 2026, written before any WHOI22 image was decoded.

**Status:** binding from here. Done before this document: SHA-256 of the two zips; member lists; MD5 of the stored bytes of every member (no image decoded); duplicate counts; one attempt at the train/test label check. No image has been decoded, and no model fitted.

**Basis:** `runs/109_phase_c_protocols/PROTOCOL_WHOI22.md` (SHA-256 `d5ca26f9fbe368ad94d529ede47516115b41e5868ac88c761dfaf46b9f6b5bb0`), with the decisions of the desktop session of 6 December 2026 (`research/phase_c_step4_brief.md`). Code: `run112.py` (hash in `config.json`), importing the run 110/111 front end and head code unchanged and read-only. Track B (local approximate rebuild) is not run.

## 1. Data

| File | Bytes | SHA-256 |
|---|---:|---|
| `external_data/WHOI22/lom320075204-sup-0002.zip` | 134,211,056 | `92209ce2f44b6f9c3b554b2f84316fbd568a8ddb99e3fd90fc8ae8b10bdcfb38` |
| `external_data/WHOI22/lom320075204-sup-0003.zip` | 131,229,276 | `f435c017493e9327dc542646f7ad18271e5b2a01ce6e4783ba6a518487240c01` |

Research evaluation only, cited, not redistributed; read in place. Each zip: 3,300 TIFF, 22 class folders, exactly 150 per class (counts as the protocol expected; no revision needed). Class list as shipped (22): Asterionellopsis, Chaetoceros, Cylindrotheca, DactFragCeratul, Dactyliosolen, Dinobryon, Ditylum, Euglena, Guinardia, Licmophora, Phaeocystis, Pleurosigma, Pseudonitzschia, Rhizosolenia, Skeletonema, Thalassiosira, ciliate, detritus, dinoflagellate, nanoflagellate, other_lt20, pennate. Whether these match the paper's table could not be checked (the paper is behind the publisher's bot check). Years in the file names: 2004, 2005 and also 2006 (sup-0002: 167 / 2,644 / 487; sup-0003: 171 / 2,670 / 458, plus one file named `Copy of 2006_040_124009_1434.tif`). 37 of the 40 sample days of sup-0002 also occur in sup-0003, so frames of the same water sample are in both splits and image-level intervals are optimistic.

## 2. Which zip is training: not verified from the paper

Primary reading: **sup-0003 = training, sup-0002 = test**, from the download configuration of Maracani et al. (`Malga-Vision/plankton_transfer`, `config/datasets.yaml`, read in step 1; text read, not the paper). One attempt at a primary check (the publisher page, one fetch) returned HTTP 403 and no other source was read, so the label is **unconfirmed by the paper**. The **swapped direction (sup-0002 train, sup-0003 test) is run as a declared sensitivity** and reported alongside; the primary direction is fixed now and is not chosen on results.

## 3. Cleaning and duplicates (MD5 of the stored bytes)

- Two members of sup-0002 fail the zip integrity check (`detritus/2005_052_144204_122.tif`: CRC mismatch; `detritus/2005_052_144204_135.tif`: bad magic number in the header). The archive hash is the one recorded at download, so whether the damage is in the supplement itself or in transfer is unknown. They are unreadable and **dropped**; sup-0002 therefore has 3,298 readable images.
- Duplicates by bytes: sup-0002 has 3 groups (6 images) and sup-0003 6 groups (12 images), **all with conflicting labels** (the same bytes filed under two classes); 4 byte-identical images occur in both zips, also with conflicting labels. Rules (protocol section 4): conflicting-label copies are dropped from the set they sit in; a training image whose bytes occur in the test set is dropped from training; nothing is redrawn.
- Result, primary direction (train sup-0003, test sup-0002): train 3,284, test 3,292 (4 training images dropped for occurring in the test zip; the within-set conflict drops are 12 in train and 6 in test). Swapped direction: train 3,288, test 3,288. Counts per class are 143 to 150 (train) and 148 to 150 (test) in the primary direction; the test set is not exactly class-balanced, so accuracy and balanced accuracy differ slightly. Per-class counts: `work/clean_stats.json`.

## 4. Models (heads refitted on the training images of each direction; every hyperparameter frozen)

- **LIB-R4 v2** (primary): run 108 recipe: Swin-T, frozen run 044 estimators (15 estimates after the FeretDiameter to measured `qc_log_major_px` swap), 7 direct measurements, 23 library columns, Ridge(alpha 1) and PCA(4, seed 42) residual (**k = 4**), EBM head cloned from the frozen LIB-R4 head (3 interactions), interactions limited to run 105's allowed group pairs, inverse class-frequency weights (almost flat here). Estimates only (no feature file exists for these images). G1 off.
- **Image-only** (primary paired comparator): run 092 head recipe, `StandardScaler` and `LogisticRegression(C=1, class_weight="balanced", max_iter=1000, random_state=42)` on the Swin-T features.
- **LIB-R4** (secondary), **LIB-D** (descriptive, no estimates, 34 columns).
- **k = 0 variants** (descriptive): V2, LIB-R4 and LIB-D without the 4 residual components.
- **G1 variant** (descriptive, post-processing of the fitted V2 head, no refit): monotone constraints on the pairs with a clear WHOI22 counterpart: `Chaetoceros` skel_end_pts increasing and Solidity decreasing; `Rhizosolenia` Eccentricity increasing. The other declared pairs have no counterpart among the 22 classes.

## 5. Metrics and bootstrap

Macro-F1 (primary; mean over classes with a true or predicted image, here all 22), accuracy, balanced accuracy, ECE (15 bins), Brier, per-class F1 and recall, Bray-Curtis on the class histogram (near-trivial for a near-balanced test set), confusion matrix. Paired image bootstrap: 2,000 draws, seed 42, the same resampled images for every model. Paired differences: V2 minus image-only (primary), V2 minus LIB-R4, V2 with G1 minus V2, LIB-R4 minus image-only, LIB-D minus image-only, V2 minus LIB-D, V2 k=0 minus V2, V2 k=0 minus image-only. A paired claim needs the same sign for macro-F1 and accuracy.

## 6. Success criteria and wording (fixed now)

Roadmap target: macro-F1 of LIB-R4 v2 at least 0.91 in the primary direction. Minimum claim: lower bound of its macro-F1 above 0.900 and accuracy above 0.88. Published comparators (not re-run): Sosik & Olson 88% accuracy; Zheng et al. 2017 F 0.900 (quoted as read in Maracani's table; its definition, macro or weighted, was not verified); ViT ensemble 0.966; EDeiT 0.995. Comparison with them is indicative: grayscale front end, a 3,300-image training set, estimates for the named inputs, and 6 images dropped by the rules above. Image-level intervals are optimistic because frames of one sample sit in both splits. Kill rule: runs 110 (WHOI 2014 D1 0.288, lower bound 0.259) and 111 (ZooLake) have both failed, so the roadmap claim reads "first glass-box IFCB classifier with cross-site evidence"; a pass here would be a different statement and is reported as such. The result is reported whatever it shows.

## 7. No-change rule

No class set, direction, cap, setting or threshold changes after the first test number. Nothing is selected on the test images. The swapped direction is a sensitivity, not a selection.

# PROTOCOL_ZOOLAKE: DRAFT, not pre-registered

Draft of 6 December 2026 for review by the desktop session. Binding only after a dated amendment written before any ZooLake image is decoded for scoring. Facts and verification status: `LITERATURE_PROTOCOLS.md` section 3. **No ZooLake file is local; every file must be approved for download (`DOWNLOADS.md` items 4 and 5).**

## 1. Questions and claims

- **ZooLake (in distribution):** train on ZooLake, test on its test split. Beat the published feature model (MLP on the shipped features, macro-F1 about 0.75 mean of four seeds, 0.768 best seed, 0.762 ensemble average; the roadmap's 0.768 is the best seed). Roadmap target macro-F1 at least 0.86.
- **ZooLake2 out-of-dataset days:** train on ZooLake2.0 in-distribution training split, test on the 10 out-of-dataset day cells. Roadmap target macro-OOD F1 at least 0.61 with no use of OOD data in training (BEsT: macro-OOD F1 0.610, micro-OOD 0.761, accuracy 0.829 / 0.832).
- **Library transfer:** ZooLake is a lake camera (Dual Scripps Plankton Camera), not an IFCB, so this is the test of whether the named-measurement library transfers.

## 2. Data and splits (all to be confirmed on the landing pages, which could not be read by script)

- ZooLake: 17,943 images, 35 classes, 70:15:15 train/val/test as published (Kyathanahally 2021, Sec. 2.5). **Use the official split files if the record ships them; otherwise the split cannot be reproduced exactly** (random seed not published as far as read) and the result is labelled "ZooLake, re-split".
- ZooLake2.0: 29,499 images, 35 classes, 80:5:15 ID split (stratified), 10 OOD day cells (each up to 1,000 images, hours 01/06/11/16/21). Use the official file listing for the cells.
- Bootstrap group: the day for OOD cells (10 clusters) and the image for ZooLake ID (no groups published; images from the same day are likely in several splits, which makes the ID score optimistic for every model alike; state it).

## 3. Class set, cleaning, duplicates

- All 35 classes as published (no merging); classes of ZooLake2.0 that are junk-like (unknown, dirt) are kept because the published BEsT numbers include them. Per-class counts are only in a figure of the paper; take them from the record.
- MD5 duplicate check across all splits (same class keep one, conflicting drop, test copy in train: drop from train). No resizing is added beyond the frozen front end.
- Grayscale: frozen front end converts to `L` (run 100). **Colour is discarded**; the published MLP uses colour features. Declared as a disadvantage and not changed.

## 4. The front end on a different camera: the 15 IFCB estimators

The run 044 regressors predict IFCB named features (Area, Eccentricity, biovolume, texture, ...) from Swin features. On DSPC images those estimates are IFCB-feature estimates of lake zooplankton, never validated, and the pixel scale differs per object. Options:

1. **Drop the estimators ("LIB-D").** Inputs: 7 direct measurements, 23 library columns, 4 residual PCs; no estimated named features. Honest names on every input; loses the estimates' information.
2. **Keep the frozen estimators, zero-shot,** and let the refitted head use them. Tests transfer of the estimators, but the "named" inputs are only IFCB look-alikes.
3. **Refit the estimators against ZooLake's own shipped 111 features** (if shipped). New model, new names, no longer LIB-R4 v2; a "recipe transfer" rather than a frozen-model test. Needs a new amendment for the estimator code.
4. **Add direct counterparts** for estimated features (library code) – forbidden: code is frozen.

**Recommend: report option 1 and option 2 side by side, with option 1 as primary** (named inputs stay honest; the claim becomes "the named-measurement library plus direct measurements transfer"). Option 3 as a clearly labelled later variant only if both fall short.

## 5. Refit and frozen parts

Frozen: Swin-T, `library.py`, direct measurement code, run 108 code, hyperparameters. Refitted on the ZooLake (or ZooLake2.0) training split: fill medians; Ridge/PCA(4) residual (against Swin features), the 35-class EBM head (3 interactions, physically allowed group pairs, inverse class-frequency weights; a 300-fold imbalance makes the weights extreme, so report also with weights square-rooted as a sensitivity); the image-only logistic head. No recorded features exist for the 15 estimates; the head is trained and tested on estimates, as in `PROTOCOL_WHOI2014.md` decision 3(a).

**G1 monotone curves:** the 10 declared pairs are Med/IFCB-class-specific and **no ZooLake class has a clear counterpart** (Chaetoceros, Leptocylindrus, Proboscia/Rhizosolenia, Prorocentrum are marine diatoms and dinoflagellates). **Recommend G1 off** for ZooLake; declare that no monotone constraint is carried over.

## 6. Comparators

1. Image-only (Swin-T + logistic), same split and class weights. Primary paired comparator.
2. LIB-R4 (run 096 recipe) refit (secondary); LIB-D.
3. Published: MLP on features (0.75 mean, 0.768 best seed, 0.762 ensemble), ensemble 0.927 (Kyathanahally 2021), EDeiT 0.984 (Kyathanahally 2022, per earlier project note, not re-read), BEsT OOD 0.610 macro / 0.761 micro. Not re-run.

## 7. Metrics

Macro-F1 (primary), accuracy, balanced accuracy, ECE (15 bins), Brier, Bray-Curtis and NMAE (Chen et al. Eq. 18 and 19) per OOD cell and averaged, per-class recall and F1; for OOD report **macro-OOD** (mean over 10 cells) and **micro-OOD** (merged cells) as Chen et al. define them.

## 8. Bootstrap and decision rule

- ID: image bootstrap, 2,000 draws, seed 42, paired.
- OOD: cluster bootstrap over the 10 cells (very few clusters, so intervals are wide) and, secondarily, over images; report both.
- **Success criteria (roadmap section 5):** ZooLake macro-F1 at least 0.86 and lower bound above 0.768 (use the best-seed constant, the strictest); ZooLake2 OOD macro-F1 at least 0.61 without OOD training. Minimum claim: beat 0.768 in distribution.
- **Kill rule:** failing to beat 0.768 on ZooLake together with failing 0.27 on WHOI 2014 narrows the claim (roadmap W5).
- **Caveat on the OOD benchmark:** the published BEsT numbers were measured on cells that were also used for model selection (authors say validation-like); our run uses no OOD data at all, so our number is a cleaner test than the one it is compared with, and a pass is not a win over a clean competitor.

## 9. Open decisions

1. **Estimators** (options 1 to 3 above). **Recommend 1 primary, 2 secondary.**
2. **Is ZooLake worth running if the estimators are dropped?** It then tests a different model (LIB-D). The roadmap names it "a real test of whether the library transfers"; yes. **Recommend run.**
3. **Official split files.** If absent, ID results are labelled re-split. **Recommend checking the record listing before the amendment.**
4. **Class weights** for extreme imbalance: plain inverse versus square root. **Recommend inverse (frozen recipe) primary, square root as sensitivity.**
5. **Verification of Chen 2024 Sec. IV** on which cells were used for selection, before the claim wording is fixed.
6. **G1 off** (above). Confirm.
7. **ZooLake DOI correction:** 10.25678/0004DY (ZooLake) versus 10.25678/000C6M (ZooLake2).

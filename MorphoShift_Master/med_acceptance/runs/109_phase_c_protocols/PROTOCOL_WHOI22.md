# PROTOCOL_WHOI22: DRAFT, not pre-registered

Draft of 6 December 2026 for review by the desktop session. Binding only after a dated amendment written before any WHOI22 image is decoded for scoring. Facts and verification status: `LITERATURE_PROTOCOLS.md` section 2.

## 1. Question and claim

Train on the WHOI22 training split, test on its native test split, and compare LIB-R4 v2 with the published feature models (SVM on hand-crafted features, 88% accuracy, Sosik & Olson 2007; multiple kernel learning F 0.900, Zheng et al. 2017) and the published black boxes (ViT ensemble 0.966, EDeiT 0.995). Roadmap target: macro-F1 at least 0.91; must beat 88% accuracy and F 0.900.

## 2. Can the exact benchmark be matched?

| Question | Finding |
|---|---|
| Is the exact image list published? | Very probably yes, as the **supplement archives of Sosik & Olson 2007** (`lom320075204-sup-0003.zip` train, `lom320075204-sup-0002.zip` test), which Maracani et al.'s download config uses. Contents, sizes, per-class counts and licence are UNVERIFIED (Wiley blocked the reader) |
| Are the images in the local zips? | **No.** WHOI22 images are from Woods Hole Harbor, late fall to early spring 2004 and 2005 (Kyathanahally et al. 2022); the local zips start in 2006 |
| Class list | 22 categories, mostly phytoplankton at genus level. **The list was not read** (needs the Sosik & Olson full text) |
| 150 / 150 per class | derived (6,600 images, native test set equal in size to the training set), not stated |

**Therefore:** the **exact** benchmark needs one download (`DOWNLOADS.md` item 3, user approval, journal terms to be read by the user). Without it, any rebuild from the local zips is **"approximate WHOI22" only** (roadmap rule) and must never be compared with 0.900 / 0.966 as if equal.

## 3. Two tracks

### Track A: exact WHOI22 (only after the supplements are approved and obtained)
- Train = `sup-0003` images, test = `sup-0002` images, as published. Verify first, from the file lists only: 22 class folders, equal count per split, 150 images per class per split. If the counts differ, stop and revise this protocol.
- Label: "WHOI22 (Sosik & Olson 2007 supplement split)".

### Track B: approximate WHOI22 (runs now, from local data)
- Class list: the 22 categories of Sosik & Olson, once read, mapped to local folder names where a clear match exists. If the list is unavailable, **do not guess**; use the 22 largest local folders with at least 300 training-pool images (declared and frozen in the amendment), and call it "22-class MVCO subset" rather than WHOI22.
- Draw: for each class, seeded random sample (seed 42) of 150 train and 150 test **bins-disjoint** (no sample bin in both splits; images of one bin share a water sample), years 2006 to 2013 (not 2014).
- Label: "approximate WHOI22, local rebuild; not the Sosik & Olson image set". Results reported but **not scored against the roadmap target**, only shown beside it.

## 4. Cleaning and duplicates

MD5 of all selected files; exact duplicates inside a class: keep one; across train and test: drop from train and redraw nothing (count dropped); conflicting labels: drop. No pHash. Unreadable: drop and log. If Track A is used, the published lists are left untouched except for these hash drops (counts reported).

## 5. Refit and frozen parts

Frozen: Swin-T, run 044 regressors, direct measurements, `library.py`, run 108 code. Refitted on the 3,300 training images: median fills, Ridge/PCA(4) residual, EBM head with 22 classes (inverse-frequency weights are flat here), image-only logistic head. With only 3,300 rows, PCA(4) and Ridge are estimated on very little data; this is reported, and a no-residual variant (k=0) is a descriptive sensitivity (run 101: k=0 loses about 0.9 F1 at Med scale).
Input policy and G1: same options as `PROTOCOL_WHOI2014.md` decisions 3 and 4. WHOI22 images carry no recorded features (the original files are images); estimates only.

## 6. Comparators

1. Image-only (Swin-T + logistic) on the same split, primary paired comparator.
2. LIB-R4 refit (secondary); LIB-D (no estimators, descriptive).
3. Published: Sosik & Olson 88% accuracy; Zheng 2017 F 0.900; ViT ensemble F1 0.966; EDeiT 0.995. Not re-run. **Zheng's F is quoted as in Maracani's table; its exact definition (macro or weighted) was not read.**

## 7. Metrics

Macro-F1 (primary, equals the F1 reported by Maracani and Kyathanahally as the unweighted mean over classes), accuracy, balanced accuracy (equal to accuracy here since the test is class-balanced; report both), ECE (15 bins), Brier, per-class F1, Bray-Curtis on the class histogram of the test set (trivial for a balanced test; included for completeness), and the confusion matrix.

## 8. Bootstrap

No group structure exists in the published test set (random images). Primary: image bootstrap, 2,000 draws, seed 42, paired across models. For Track B the bin is the cluster. State plainly that an image-level interval is optimistic if neighbouring frames of one cell are in the test split, which cannot be checked for Track A.

## 9. Success criterion

Roadmap: macro-F1 at least 0.91 (Track A only), beating 0.900 and 88%. Minimum claim: lower bound of the LIB-R4 v2 macro-F1 above 0.900 and accuracy above 0.88. On Track B no pass or fail is declared.

## 10. Open decisions

1. **Obtain the exact set?** (a) Ask the user to approve the two Wiley supplements; (b) skip WHOI22 exactness and run Track B only; (c) drop WHOI22 from the claim. **Recommend (a), after the user has read the journal terms; Track B as a pilot only.**
2. **Class list** for Track B: obtain from the paper (open copy) versus 22 largest local folders. **Recommend: read the paper's class table first (also needed to map Track A's folder names).**
3. **Residual k** at n = 3,300: keep k=4 (frozen recipe) or k=0. **Recommend k=4 primary, k=0 reported.**
4. **G1 and input policy:** as in `PROTOCOL_WHOI2014.md`, decisions 3 and 4. **Recommend estimates only, G1 off for the primary number.**
5. **Order of work:** WHOI22 is the cheapest (6,600 crops, 0.2 to 1.3 h) and the least protected against optimism; run it **last** among the three, after the amendment and, if possible, Track A.

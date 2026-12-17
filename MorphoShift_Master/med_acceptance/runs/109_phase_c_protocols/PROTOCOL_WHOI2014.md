# PROTOCOL_WHOI2014: DRAFT, not pre-registered

Draft of 6 December 2026 for review by the desktop session. Nothing here is binding until a dated amendment is written before any 2014 image is decoded for scoring. Source facts and their verification status: `LITERATURE_PROTOCOLS.md` section 1; data counts: `DATA_SURVEY.md`; compute: `FEASIBILITY.md`.

## 1. Question and claim

Train on WHOI-Plankton 2006 to 2013, test on the 2014 year as in Orenstein et al. 2015, and compare LIB-R4 v2 (glass box) with the published random forest on 229 features (accuracy 90.8%, mean daily unweighted F1 0.27), the published CNNs (92.8% / 0.36 and 93.8% / 0.42), and our own image-only comparator. Roadmap target: daily macro-F1 at least 0.42 (parity with the fine-tuned CNN); the claim needs at least beating 0.27.

## 2. Data and splits

- **Train pool:** `WHOI_Kaggle_all/whoi_plankton_kaggle_v2.zip`, years 2006 to 2013 only (458,635 images, 81 classes, no `mix`/`detritus`). Instruments IFCB1 and IFCB5 both used.
- **Test:** `WHOI_Kaggle_2014/whoi_plankton_2014_kaggle.zip`, all 2014 images (329,832; 27 test days, 136 bins). Group = day of year (from the file name); inside a day, bin = `IFCBn_YYYY_DDD_HHMMSS`.
- The 2014 images inside the all-years zip are not used (they duplicate the 2014 zip).
- Validation: none tuned. Every hyperparameter stays at its frozen value (EBM settings of run 108; image-only `StandardScaler` + `LogisticRegression(C=1, class_weight="balanced", max_iter=1000)` as run 092). No model selection on 2014.
- Day-grouped split inside the training pool is only used for a sanity grouped CV of the refit (descriptive, by year, not used for any decision).

## 3. Class set

- Labels = folder names. **Scored class set** = folders with at least 30 training images and at least one 2014 test image (78 folders; list written to the amendment). A 2014 image from a folder not in the scored set (for example `Akashiwo`, `Cochlodinium`, `Didinium_sp`, `Euplotes_sp`, `Strombidium_capitatum`, `bead`, `bad`, `spore`, `pollen`, `mix_elongated`, `Ciliate_mix`, `other_interaction`, `G_delicatula_detritus`) is **excluded from the point metrics** and reported as an unseen-class share with the model's prediction distribution (descriptive).
- No class merging. This differs from the paper (70 classes, label set not published here).
- **`mix` and `detritus`: see open decision 1.** Primary proposal: both absent from training and from the scored test, so the benchmark is "plankton-only WHOI 2014".

## 4. Cleaning and duplicates

1. MD5 of every PNG's bytes (train pool and 2014 test, all folders). Same class: keep the first path in sorted order. Conflicting labels: drop every copy. A test image whose hash occurs in the training pool: drop from the **training** side (test unchanged).
2. Unreadable files: log and drop from every model.
3. No size filter, no pHash step.
4. **Training cap (open decision 2):** per-class cap `C` by seeded random sampling (seed 42) over the training pool, then the class counts are written to the amendment.
5. **Test cap:** none for plankton classes (27,330 images). `mix` and `detritus`, if scored, are sampled day-stratified (open decision 1).

## 5. What is refitted, what stays frozen

Frozen: Swin-T backbone; run 044 regressors (15 estimated IFCB features, FeretDiameter replaced by the measured `qc_log_major_px`); 7 direct measurements; `library.py` (hash-locked, 23 columns); all code paths of run 108 (`matrices`, `fit_fold`, `monotonize`).
Refitted on the training pool: fill medians; Ridge(alpha=1) and PCA(4, random_state=42) residual; the EBM head (3 interactions, physically allowed group pairs, inverse class-frequency weights); the image-only logistic head; optional Platt/temperature scaling is **not** applied (run 102 showed source-fitted calibration hurt LIB-R4).

**Input policy (open decision 3): the Med head used recorded features (run 095). WHOI images have no recorded features in the zips.**

## 6. Comparators

1. **Image-only (Swin-T + logistic), same pool, same cap, same classes.** Primary paired comparator.
2. **LIB-R4 (run 096 recipe), refitted the same way,** only to show whether the v2 changes matter (secondary).
3. **LIB-D, estimator-free ablation** (7 direct + 23 library + residual, no 15 estimates), descriptive, to show how much the estimators carry on a new site.
4. **Published:** RF (229 features) 90.8% / 0.27; CNN_P 92.8% / 0.36; CNN_FT 93.8% / 0.42. Not re-run. Comparison is indicative because the training pool, class set and `mix` handling differ (section 8).

## 7. Metrics

Primary: **mean daily macro-F1** (defined in 7.1) over the 27 test days.
Also: macro-F1 over the pooled test (all 27,330 images); accuracy; balanced accuracy; ECE (15 bins, top-label); multiclass Brier; **Bray-Curtis** abundance error per day (sum |n̂-n| / sum(n̂+n) over classes, from predicted vs true class counts) and its mean over days; per-class recall and F1; prediction distribution for unseen-class folders; residual share and library NaN rate for LIB models.

### 7.1 Daily F1 definition (the paper does not publish its absent-class rule)
For each test day, per-class F1 over the scored classes, then the unweighted mean over classes; then the mean over days.
- **D1 (primary):** classes with at least one true or at least one predicted image that day (union). A spurious prediction of an absent class lowers that day's score; a class with neither is skipped.
- **D2 (sensitivity):** only classes with at least one true image that day.
- **D3 (sensitivity):** all scored classes, zero where undefined.
Report D1, D2, D3 for every model. Decision rules use D1 and require the sign of the paired difference to agree under D2.

## 8. Where the published protocol cannot be matched

| Published | Here | Effect |
|---|---|---|
| 70 classes, 3.4 M ROIs, random 20% of pre-2014 (about 650,000) | 81 folders, 458,635 images before cap, `mix`/`detritus` absent, cap C | different training pool and priors |
| `mix` (about 60% of test) counted | excluded (primary) | accuracy not comparable; daily F1 likely higher or lower, direction unknown |
| RF on recorded v2 features | LIB-R4 v2 on estimates | feature-model comparison is across different feature sets |
| Absent-class rule unpublished | D1 to D3 | 0.27 / 0.42 are indicative only |

## 9. Bootstrap and decision rule

- Cluster bootstrap over the **27 test days**, 2,000 draws, seed 42, draws shared across models, 2.5/97.5% quantiles (paired difference LIB-R4 v2 minus image-only, and each model minus the published constants 0.27 and 0.42, which carry no sampling error here and are stated as such).
- Because there are only 27 days, intervals will be wide. A secondary bootstrap resamples bins within days.
- **Success (roadmap section 5):** LIB-R4 v2 mean daily macro-F1 D1 at least 0.42, with the lower bound of its interval above 0.27. **Minimum claim:** the lower bound above 0.27 (beats the feature model). **Kill rule (roadmap W5):** not beating 0.27 on WHOI 2014 and ZooLake narrows the claim to "first glass-box IFCB classifier with cross-site evidence". Superiority over image-only is reported, not required.

## 10. Open decisions (numbered, with recommendation)

1. **`mix` and `detritus`.** (a) Exclude both from training and test: plankton-only benchmark, runnable now. (b) Include with a day-stratified sample of 3,000 `mix` and 3,000 `detritus` from 2014 in the test, but still none in training: pointless, they can never be predicted. (c) Obtain pre-2014 `mix` and `detritus` (darchive per-year zips, download needs approval, `DOWNLOADS.md` item 1), train with them capped at C, test with day-stratified samples. **Recommend (a) as primary and (c) as the follow-up that makes the number comparable with 0.27 / 0.42.**
2. **Training cap C.** 1,000 (50,169 images), 2,000 (80,095), 5,000 (136,386), none. **Recommend 2,000 primary**, 5,000 as sensitivity if time allows (FEASIBILITY: 3 h at 0.1 s per crop, 21 h at 0.7 s).
3. **Input policy for the head.** (a) Train and test on estimates (what is deployable on any images). (b) Train on recorded IFCB features, test on estimates (the run 095 policy; needs the IFCB Dashboard per-bin feature files, `DOWNLOADS.md` item 2, and the estimators were fitted to Med feature definitions, which may differ from MVCO v2). (c) Both. **Recommend (a) primary**; (b) only if the user approves the feature download, as a descriptive variant. Under (a) the explanation is on estimated named inputs, which is the honest deployed condition.
4. **Monotone G1 curves.** The 10 declared pairs: Chaetoceros_spp skel_end_pts up and Solidity down; Chaetoceros curvisetus group skel_end_pts up and chain_width_minima up; Pyramimonas FeretDiameter down; Cryptophyceae Area down; Leptocylindrus Eccentricity up; Centric_diatoms Eccentricity down; Proboscia/Rhizosolenia Eccentricity up; Scrippsiella Solidity up. WHOI folders with a clear counterpart: `Chaetoceros` (2 pairs), `Leptocylindrus` (1), `Rhizosolenia` (1), `Pyramimonas_longicauda` (1, only 616 images; the swapped FeretDiameter becomes `qc_log_major_px`). (a) Do not apply G1 at all (the head is a refit on a different class set). (b) Apply to the 4 to 5 pairs with clear counterparts, declared in the amendment. (c) Both. **Recommend (c): (a) is the primary number (clean refit), (b) is a descriptive variant** showing the monotone cost.
5. **Daily-F1 rule.** D1 primary (above). Confirm.
6. **Model named.** LIB-R4 v2 primary; LIB-R4 secondary (roadmap: compare on the same new data). Confirm.
7. **Test-year inclusion of IFCB1.** Keep both instruments (as run 100); IFCB1-only as sensitivity.
8. **Unseen-class folders** reported descriptively only (not scored). Confirm, or score them as errors.

## 11. Procedure after pre-registration (not done here)

Amendment (dated, hashes of the member lists and of this protocol) then smoke 50 crops, chunked full pass (resumable), fit heads, one scoring pass, REPORT. No threshold, class set or cap changes after the first number is visible.

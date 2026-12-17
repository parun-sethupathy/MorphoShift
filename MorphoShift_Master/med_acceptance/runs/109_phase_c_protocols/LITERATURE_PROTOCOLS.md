# LITERATURE_PROTOCOLS: published protocols and numbers for the three Phase C benchmarks

Date: 6 December 2026. Sources were open web pages read by four sonnet web-fetch workers (reports are model output and were checked against the earlier project notes where possible). Tags: **[V]** read in the source text by a worker; **[V-sum]** came from a model-extracted summary of a long page, so treat as likely but not confirmed; **UNVERIFIED** not read. Several publisher pages were blocked (Wiley 403, darchive 403, Eawag landing pages behind a proof-of-work bot check, PMC reCAPTCHA); each affected item is marked. No data file was downloaded.

## 1. WHOI 2014 temporal (Orenstein et al. 2015)

**Citation.** Orenstein, Beijbom, Peacock, Sosik, "WHOI-Plankton: A Large Scale Fine Grained Visual Recognition Benchmark Dataset for Plankton Classification", CVPR 2015 FGVC3 workshop note, arXiv:1510.00745, doi:10.48550/arXiv.1510.00745. A 2-page paper with one figure and **no numbered tables**; everything is in prose, so "table" below means the section of the text. The brief's title wording is not the paper's.

| Item | Published statement | Where | Status |
|---|---|---|---|
| Data | More than 3.4 M expert-labelled ROIs, 70 classes, over 8 years of IFCB data at MVCO. `mix` has about 2 M ROIs; other classes range from hundreds to hundreds of thousands | Sec. 1, 2 | [V] |
| Training | All data before 2014; a random 20% of all pre-2014 ROIs (about 650,000) used for all three classifiers | Sec. 3.1, 3.2 | [V] |
| Test | "Each hour of labeled data in 2014" is an independent test set. Labelled hours are two random full hours about every two weeks | Sec. 2, 3.1 | [V] |
| Class balancing, caps | None described. Class counts left as in nature; no subsampling of `mix` | Sec. 2, 5 | [V] (absence) |
| `mix` in the metric | `mix` is one of the 70 classes and nothing says it is excluded, so it appears to enter both accuracy and the F1 mean. This is an inference | Sec. 2, 4 | inference |
| `detritus` | Not mentioned in the paper | | UNVERIFIED |
| RF | 200 trees, 229 features "including morphological descriptors, texture metrics, invariant moments", defined in Sosik & Olson 2007 | Sec. 3.2 | [V] |
| CNN_P | CIFAR10-style network modified for 64x64 input, trained from scratch on plankton only, 20,000 iterations, learning rate 0.001 | Sec. 3.2 | [V] |
| CNN_FT | VGG16 (ILSVRC-2014) fine-tuned, images centred in a 226x226 grid; fine-tuning hyperparameters not given | Sec. 3.2 | [V] |
| Accuracy | RF 90.8%, CNN_P 92.8%, CNN_FT 93.8%. An all-`mix` predictor would score about 60% | Sec. 4 | [V] |
| Daily F1 definition | "the unweighted F1 score was computed for each class for each day in 2014"; "The mean of average F1 scores was taken over all the days in 2014." Fig. 1 caption: each point is the score over all labelled samples of that day; error bars are standard error over classes | Sec. 3.1, 4, Fig. 1 | [V] |
| Daily F1 numbers | RF 0.27, CNN_P 0.36, CNN_FT 0.42 | Sec. 4 | [V] |
| Absent classes | "all 70 classes were not necessarily present in any given day". How a class with no true samples on a day is scored (undefined, zero, or dropped) is **not stated** | Sec. 3.1 | UNVERIFIED (a gap in the paper) |
| Number of test days or ROIs | Not stated in text | | UNVERIFIED |
| Data location | `https://github.com/hsosik/WHOI-Plankton` (repo holds only README and MIT LICENSE; README now says "> 3.5 million images" in 103 categories); citable data DOI 10.1575/1912/7341 (WHOI darchive, **403 to automated fetch**, file list and archive licence UNVERIFIED) | paper closing line; README | partly [V] |

**Where our local data can and cannot match.**
- Same instrument, same site, same test year. 2014 test: 27 test days in the 2014 zip (labelled days of the year, consistent with the biweekly schedule).
- The local training pool (2006 to 2013, 458,635 images, 81 classes, no `mix`/`detritus`) is a different, smaller, `mix`-free subset of the 3.4 M ROIs. The class count (81 local, 103 in the README, 70 in the paper) does not agree anywhere. An exact reproduction of the 70-class label set and the 20% random draw is **not possible**; see `PROTOCOL_WHOI2014.md`.
- The RF's 229 features are the IFCB "v2" feature set (ifcb-analysis wiki "Feature File Documentation" lists v2 with Hausdorff, moment invariants, texture, wedge and ring columns, plus HOG columns [V], but the total of 229 was not checked). Whether per-ROI feature files ship with the labelled set is UNVERIFIED; the IFCB Dashboard lists per-bin "features" downloads for MVCO [V]; anonymous access UNVERIFIED.

**Mean daily macro-F1 as we will compute it (proposal, see protocol):** the paper gives per class per day F1, averaged. Because the absent-class rule is unpublished, the draft fixes one (average over classes with at least one true or one predicted ROI that day) and reports the alternatives as sensitivities.

## 2. WHOI22 (Sosik & Olson 2007; Zheng et al. 2017; Maracani et al. 2023; Kyathanahally et al. 2022)

| Item | Published statement | Status |
|---|---|---|
| Sosik & Olson 2007, Limnol. Oceanogr.: Methods 5:204-216, doi:10.4319/lom.2007.5.204 | 22-category classifier, hand-crafted features (size, shape, symmetry, texture, invariant moments, diffraction-pattern sampling, co-occurrence) with feature selection then SVM; "88% overall accuracy" on an independent test set; per-category accuracy 68% to 99% | abstract [V] (via Crossref/OpenAlex); full text **not read** (Wiley 403) |
| Feature count (brief: 131), per-class table, worst genus (roadmap: Chaetoceros 79%), images per class | | UNVERIFIED |
| Zheng et al. 2017, "Automatic plankton image classification combining multiple view features via multiple kernel learning", BMC Bioinformatics 18:570, doi:10.1186/s12859-017-1954-8 | WHOI22 F 0.900, Kaggle38 0.846, ZooScan20 0.894 (as quoted in Maracani's results table) | numbers [V] in Maracani; Zheng's own text not read |
| Maracani et al. 2023, Sci Rep 13:10443, doi:10.1038/s41598-023-37627-7 (CC BY 4.0) | Table 1: WHOI22 6,600 images, 22 classes. "The dataset is natively available with a test set, with a number of images equal to the training set." WHOI22 is "a subset of the WHOI dataset, introduced in" Sosik & Olson. Years for the 22-class images, selection method and file list not stated. Results: ViT 0.959/0.959, ensemble 0.966/0.966 (acc/F1) | [V] (Europe PMC XML, Datasets section) |
| Kyathanahally et al. 2022, Sci Rep 12:18590, doi:10.1038/s41598-022-21910-0, arXiv:2203.01726 | "WHOI": IFCB data from Woods Hole Harbor, "late fall and early spring in 2004 and 2005", 6,600 greyscale images, 22 classes, equal number per class, splits "kept the same as in the original dataset". EDeiT 0.995 acc / 0.995 F1 | [V] for the dataset text; the 0.995 is [V-sum] |
| 150 train / 150 test per class | Derived: 6,600 / 22 / 2 = 150. Not stated in any text read | derived |

**Where the images are (key finding).**
- Maracani's repo config (`Malga-Vision/plankton_transfer`, `config/datasets.yaml`) downloads WHOI22 from the **Sosik & Olson 2007 journal supplements**: training archive `lom320075204-sup-0003.zip`, test archive `lom320075204-sup-0002.zip` on `aslopubs.onlinelibrary.wiley.com/action/downloadSupplement?doi=10.4319%2Flom.2007.5.204&file=...` [V for the config text; contents, sizes, per-class counts, licence UNVERIFIED]. So an **official, fixed image list very probably exists** as those two archives.
- **The local zips cannot contain the WHOI22 images.** The images date from 2004 to 2005 (Woods Hole Harbor, Kyathanahally) while the local zips start in 2006 (MVCO). Any local rebuild is therefore, by construction, "approximate WHOI22" only, as the roadmap requires.
- The WHOI-Plankton 2014 per-year zip pattern on darchive (`.../handle/1912/7350/2014.zip`, handles 7342 to 7350 for 2006 to 2014) is from Maracani's config [V]. Not the 22-class subset.

## 3. ZooLake and ZooLake2 out-of-dataset

### ZooLake (Kyathanahally et al. 2021)
Citation: Kyathanahally et al. (first author per earlier notes; full author list not verified), "Deep learning classification of lake zooplankton", Frontiers in Microbiology 12:746297, doi:10.3389/fmicb.2021.746297.

| Item | Statement | Status |
|---|---|---|
| Data | 17,943 manually annotated single-object images, 35 classes, Dual Scripps Plankton Camera at 3 m in Lake Greifensee, 0.5x magnification, 2018 to 2020. About 300x imbalance (dinobryon to chaoborus) | [V] |
| Split | train:validation:test = 70:15:15, same splits for all models, validation for model selection, test only at the end. Whether stratified is not stated (class distributions "similar") | [V] (Sec. 2.5) |
| Features | 64 morphological and colour features plus 44 added, "111 features" standardised; the brief and roadmap say 110. 64 + 44 = 108, so the paper's own breakdown does not add up in the text read. Feature lists are in Supplementary Sections 2 and 3 (not read). Extraction code reportedly SPCConvert | [V] / UNVERIFIED |
| Metrics | accuracy over the whole set; precision, recall and F1 macro-averaged | [V] |
| MLP on features | Table 1 reports four initial conditions. Summary-derived: accuracy/F1 0.910/0.747, 0.912/0.768, 0.910/0.748, 0.909/0.723; MLP ensemble average 0.915/0.762. **The "0.768" in the roadmap is the best of four seeds, not a mean.** Use the **mean of the four, about 0.75, and the ensemble 0.762**, and quote the range | [V-sum] |
| Ensemble | "Best_6_stack" 97.9% accuracy, 92.7% F1 (Table 1); mixed model 93.0% F1 (Table 3); abstract: "98% accuracy and 93% F1" | abstract [V]; table [V-sum] |
| Kyathanahally 2022 (arXiv:2203.01726) | EDeiT on ZooLake 0.996/0.984 per the earlier project note; this session read only the abstract | [V-prior] |

### ZooLake2.0 out-of-dataset (Chen et al. 2024)
Citation: Chen et al., "Producing Plankton Classifiers that are Robust to Dataset Shift", arXiv:2401.14256 (journal status UNVERIFIED). Code: `github.com/cchen07/Plankiformer_OOD` [V]. The first author's initials and the full author list were not verified.

| Item | Statement | Status |
|---|---|---|
| ZooLake2.0 | 29,499 images, 35 classes; extends ZooLake with more junk classes (unknown, dirt) and removes 4 mislabelled images | [V] |
| ID split | 80:5:15 train/val/test, stratified by class abundance | [V] |
| OOD cells | 10 cells, each one separate day within a 2-year gap after the in-dataset data; cells 1 to 5 random dates without blooms, cells 6 to 10 restricted to days with Chl-a under 40; each cell samples evenly at hours 01, 06, 11, 16, 21; in 9 of 10 cells capped at 1,000 random images. The 10 dates are only in Fig. 2b/3 and are **UNVERIFIED** | [V] except dates |
| Metrics | micro-OOD: merge cells and compute once; macro-OOD: compute per cell, average. Macro-F1 is the mean of per-class F1 (Eq. 16). NMAE Eq. 18 = (1/Nc) sum |n̂-n|/n; Bray-Curtis Eq. 19 = sum|n̂-n| / sum(n̂+n) | [V] |
| BEsT (BEiT ensemble, targeted augmentation, TTA) | Table II last row: micro-OOD accuracy 0.829, F1 0.761, BC 0.086, NMAE 0.261; macro-OOD accuracy 0.832, **F1 0.610**, BC 0.100, NMAE 0.398. Abstract: "83% OOD accuracy"; MobileNet 92% nominal falls to 77% OOD | abstract [V]; Table II [V-sum] |
| Caveat | The OOD cells were used for model selection, so the BEsT OOD numbers are validation-like; authors plan fresh days. Verify in Sec. IV before citing as a held-out benchmark | [V-sum], UNVERIFIED |
| Note | the roadmap target "0.61 zero-shot" is the macro-OOD F1 (0.610), not the micro (0.761) | [V-sum] |

### Data records (all UNVERIFIED beyond DOI)
- ZooLake: `https://doi.org/10.25678/0004DY` redirects (302) to `https://opendata.eawag.ch/dataset/deep-learning-classification-of-zooplankton-from-lakes`. **The roadmap note's DOI 10.25678/00C6M is wrong for ZooLake** (that is the ZooLake2 record).
- ZooLake2: `https://doi.org/10.25678/000C6M` redirects to `https://opendata.eawag.ch/dataset/data-for-producing-plankton-classifiers-that-are-robust-to-dataset-shift`.
- Both pages sit behind an Anubis proof-of-work page; file names, sizes, licence and account requirement could not be read by script. Planktonzilla's table lists ZooLake as CC BY 4.0 [V-prior] but this was not confirmed on the record.

## 4. Corrections to carry into the roadmap

1. ZooLake DOI is 10.25678/0004DY; 10.25678/000C6M is ZooLake2.
2. ZooLake features: 111 in the paper's text (not 110); the 0.768 MLP number is the best of four seeds.
3. The Orenstein paper has no tables and does not define the absent-class rule or say whether `mix` is excluded.
4. WHOI22 images date from 2004 to 2005, so none are in the local zips.
5. The Zheng 2017 title and DOI: see above (not "Zheng 2017 Marine ..." as an informal reference might suggest).

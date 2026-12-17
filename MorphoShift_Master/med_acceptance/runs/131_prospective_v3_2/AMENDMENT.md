# Run 131: pre-registered prospective test of the frozen v3.2 model

Written 12 December 2026, before any new data exist on this machine. No number in this run has been computed. This amendment is committed before any new image is requested, received or opened.

## 1. Why this run exists

The pre-specified headline of the study is LIB-R4 at 87.45 macro-F1 on the Med sealed test (run 097). That test is spent and is never scored again. Every one of the 48,206 crops of the 15 modelled classes is already used (27,385 training, 9,598 development, 11,223 sealed test), and the four Med station-days never used hold 162 crops, none in the 15 classes (run 114 `FRESH_DAYS.md`). Every external set is also spent (SYKE 2022, DAPlankton FlowCam, SEA IFCB, WHOI 2014, SYKE 2025 cohort).

The post-test model v3.2 reached 94.47 in pool cross-validation (seed 42) and 94.12 (seed 44), but those are not held-out numbers. The only honest way to report a new held-out glass-box number is to score models that are already frozen on Med IFCB data that did not exist, or were not available, when they were frozen. This run fixes the models, the data rule, the metric, the prediction and the reporting rule now, so that the score can be read as a true prospective test whenever such data arrive.

On 12 December 2026 the Zenodo API listed one version only of MedPlanktonSet (record 15471023, published 5 June 2025). No newer public release exists; new labelled days must come from the dataset authors.

## 2. Frozen models (verified 12 December 2026)

Each frozen.json lists SHA-256 hashes of every file the model needs. All listed hashes were re-checked with `sha256sum -c` on 12 December 2026 with no mismatch.

| Role | Model | Freeze record | SHA-256 of frozen.json | Files checked |
|---|---|---|---|---|
| Primary | v3.2 (v3 + BCTS, per-day EM prior, offsets; transductive per station-day) | `runs/126_v3_2_freeze/frozen.json` | `72ee7322e3672318643b369efcd0cd1b7a57036f978cf8eb7b1b1f665f3e0bd7` | 63 |
| Secondary | v3 (no per-day layer) and the image head IMG092+A6 | `runs/122_v3_freeze/frozen.json` | `7e2a78cf6b35eada5ba7c716f693369cf6dee57c7217269d6069af8d4b73a82c` | 67 |
| Secondary | LIB-R4 v2 (the model behind the 87.45 headline) | `runs/108_lib_r4_v2_freeze/frozen.json` | `3a4b8e6e71ead64351d4bfc9a8cbf4cafd0bbc7be1d116b089163995761b190d` | 15 + 3 copied outputs |

No model is refitted, retuned or re-thresholded for this test. The per-day prior step of v3.2 runs exactly as frozen (one station-day = one batch). If run 130 leads to a v3.3, v3.3 may be added as a further secondary model only by a dated addendum that records its freeze hashes and is committed before the new data are opened. v3.2 stays primary in every case.

## 3. Eligible data

1. Labelled IFCB images from the MedPlanktonSet stations (Gulf of Naples: LTER-MC, Ammontatura, Sarno river or any station of the same programme), on station-days absent from the Zenodo record 15471023 list. Days after 4 February 2025 are preferred; any day not in that list qualifies.
2. Labels assigned by the dataset's own annotators under the same protocol as the public release, without access to any MorphoShift prediction.
3. Only crops whose label maps to one of the 15 modelled classes are scored, using the class names of the run 007 manifest. Other crops are counted and listed, never scored.
4. The same consistency checks as the original data audit (runs 000–004) are applied; failures are counted and excluded.
5. Minimum size for a reportable result: at least 8 station-days and at least 2,500 crops of the 15 classes. Below that, the result is reported as a pilot and never as a headline.

## 4. Procedure on receipt

1. Before decoding any image: write a manifest (ROI, class, station, date) and a SHA-256 hash of the received archive; check that no station-day overlaps the run 007 manifest or the Zenodo list; commit the manifest and the overlap check.
2. Run each frozen model once with its frozen code (hash check first, as in runs 122, 126 and 108).
3. Compute the metrics of section 5 and write `REPORT.md`. After this single scoring, the new days are spent.

## 5. Metrics and statistics

- Primary: macro-F1 of v3.2 over the 15 classes. A class with no true crop in the new data is left out of the macro average and named; a class with fewer than 10 true crops is kept and flagged.
- Interval: paired station-day block bootstrap, 2,000 draws, seed 42, 95% percentile interval (`metrics.paired_bootstrap`).
- Secondary: accuracy, expected calibration error and Brier score for each model; paired differences v3.2 − image head, v3.2 − v3, v3.2 − LIB-R4, each with its interval; per-class F1.

## 6. Registered prediction

v3.2 macro-F1 on the new days: 89.0 to 90.5, point value 89.7.

Basis: on the original study, the glass-box model fell by 4.0 to 5.1 points from development or pool estimates (91.47 development, 92.58 pool CV of v2) to the sealed test (87.45), while the image head fell by 1.8 to 2.5 points. Applying the glass-box drop to the v3.2 pool estimate of 94.47 gives 89.4 to 90.5; the band is widened to 89.0 to allow for a later collection period. Probability that the point estimate reaches 90.0: about 40 to 50%. Expected gap v3.2 − image head: −3 to −5 points.

## 7. Reporting rule

- The result is reported whatever it shows, in the paper if available before acceptance, otherwise in a dated addendum or erratum and the repository.
- It is labelled "prospective test of the post-test model v3.2 (selected after seeing results, frozen 11 December 2026)". The 87.45 remains the pre-specified headline of the original study and is never replaced.
- A sentence of the form "the glass-box model reaches 90% macro-F1 on new data" is allowed only if the v3.2 point estimate is at least 90.0, and it must give the interval and the gap to the image head in the same sentence.
- If the minimum size of section 3.5 is not met, no headline sentence is written.

## 8. What this run does not do

It changes no model, opens no reserved-test row, reuses no spent set, downloads nothing and contacts no one. The data request to the dataset authors is drafted separately and is sent by the author, not by this run.

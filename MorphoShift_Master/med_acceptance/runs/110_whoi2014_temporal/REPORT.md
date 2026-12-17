# Run 110 report: plankton-only WHOI 2014 temporal benchmark

Date: 6 December 2026. Protocol: `AMENDMENT.md` (written 12:49, before the first 2014 feature file at 13:54 and before `metrics.json` at 15:16). All numbers are in `metrics.json`; per-image predictions in `predictions.csv`; settings and script hashes in `config.json`.

## Scope and how to read the comparisons
- Plankton only. `mix` and `detritus` are excluded from training and test, and 78 classes seen in 2006-2013 are scored (22,388 of 27,329 de-duplicated 2014 plankton images; images of classes not in the training set are reported only descriptively). Orenstein et al. 2015 scored all classes and used different splits, so their 90.8% / 0.27 / 0.36 / 0.42 are **indicative context only, not a like-for-like comparison** (see amendment section 8).
- Train 2006-2013 at a 2,000-per-class cap; test every 2014 day (27 days with scored images, 111 hour bins; IFCB1 8 days, IFCB5 19 days). Heads are trained and tested on *estimated* features (frozen run 044 regressors), G1 monotone post-processing off for the primary number.
- Daily F1: D1 (classes with a true or predicted image that day) is primary; D2 (true image only) and D3 (all classes, zero if undefined) are reported. 95% intervals are day-clustered paired bootstraps (2,000 draws, seed 42), with a bin-level bootstrap as secondary.

## Result

| Model | D1 | D2 | D3 | pooled macro-F1 | accuracy | balanced acc. | ECE | Bray-Curtis (pooled) |
|---|---|---|---|---|---|---|---|---|
| LIB-R4 v2 (primary) | 0.288 [0.259, 0.316] | 0.537 | 0.196 | 0.439 | 0.657 | 0.604 | 0.040 | 0.188 |
| LIB-R4 v2 + G1 (5 WHOI pairs, descriptive) | 0.288 | 0.536 | 0.196 | 0.439 | 0.658 | 0.604 | 0.040 | 0.185 |
| LIB-R4 | 0.289 [0.259, 0.318] | 0.538 | 0.196 | 0.435 | 0.652 | 0.599 | 0.036 | 0.196 |
| LIB-D (no estimates, descriptive) | 0.234 [0.207, 0.258] | 0.470 | 0.168 | 0.354 | 0.561 | 0.549 | 0.047 | 0.271 |
| Image-only (Swin-T + logistic) | **0.422** [0.383, 0.459] | 0.671 | 0.247 | 0.588 | 0.761 | 0.737 | 0.086 | 0.150 |

Paired differences (day bootstrap 95%):
- **V2 minus image-only: D1 -0.135 [-0.156, -0.114]; D2 -0.134 [-0.153, -0.115]; D3 -0.051; pooled macro-F1 -0.149 [-0.172, -0.110]; accuracy -0.104 [-0.135, -0.076].** Same sign under D1 and D2. The bin-level bootstrap agrees (D1 [-0.174, -0.117]).
- V2 minus LIB-R4: D1 -0.001 [-0.008, +0.005]; no difference. G1 variant minus V2: D1 -0.0002 [-0.0007, +0.0002]; no effect.
- LIB-R4 minus image-only: D1 -0.133 [-0.153, -0.114]. LIB-D minus image-only: D1 -0.189 [-0.213, -0.167]. V2 minus LIB-D: D1 +0.054 [+0.042, +0.066], so the estimated features help over the direct measurements alone.

Instrument split (descriptive): IFCB1 (8 days) V2 D1 0.298, image-only 0.419, difference [-0.148, -0.093]; IFCB5 (19 days) V2 0.283, image-only 0.424, difference [-0.168, -0.114]. The gap does not depend on the instrument.

## Against the pre-registered criteria
- Roadmap target (V2 D1 at least 0.42): **not met** (0.288).
- Minimum claim (lower bound above 0.27): **not met**; the point estimate 0.288 is above 0.27 but the interval [0.259, 0.316] includes it.
- Superiority over image-only (reported, not required): **not shown**; image-only is clearly better on every accuracy-type metric. Image-only is also the only model whose D1 (0.422, [0.383, 0.459]) is in the range of the published fine-tuned CNN (0.42), with the indicative-only caveat above.
- V2 has better calibration than image-only (ECE 0.040 against 0.086) and every term is named, but it pays about 10 points of accuracy for it on this benchmark.
- Kill rule (roadmap W5): WHOI 2014 does not beat 0.27 with confidence. The rule needs the ZooLake result too (run 111).

Per-class F1 is in `metrics.json`. For the largest classes V2 / image-only: Leptocylindrus 0.730 / 0.738; dino30 0.772 / 0.857; Cylindrotheca 0.928 / 0.966; Rhizosolenia 0.778 / 0.864; Chaetoceros 0.726 / 0.810; Guinardia_delicatula 0.543 / 0.777; Thalassiosira 0.440 / 0.632; Dactyliosolen 0.654 / 0.890. The loss is spread over the mid-sized chain and diatom classes whose shape the 23 named columns plus 4 residual components do not separate.

## Caveats
- 2014 was used once before (run 100, six mapped classes, frozen Med models); nothing was tuned on it here, and no setting changed after the first 2014 score.
- Estimated features only (no feature-file download), which is the amendment's choice; the published feature models use the real 229 features.
- The 2,000 cap limits both arms equally. The 5,000-cap sensitivity and the year-grouped CV were not run (they are descriptive extras; the primary took 8,693 s of the 12 h budget).
- Integrity: the proof script printed `hash ok 28 bad 0` and `compile ok`; run 108 `frozen.json` (12 files) still matches after the run.

# Run 102: source-fitted calibration and EM prior re-estimation at the two outside sites (amendment, 4 December 2026)

Written before any probability, calibration map or score in this run was computed. Plan: `research/ROADMAP_2026-12-04.md`,
Phase A, workstream W3. Definitions: `research/research_notes/Explainable plankton classifier roadmap/morphometrics_shift_calibration.md`
(Saerens 2002 EM; Alexandari 2020 BCTS/vector scaling before EM; Lipton 2018 BBSE as the label-shift guard).

## Status
- Exploratory diagnostic on frozen models. No class head is refitted; only post-hoc calibration maps (≤ 30 parameters each)
  are fitted, on Med **development** data with Med labels.
- SYKE Utö 2021 (run 099) and WHOI 2014 (run 100) labels are used **only for scoring**, never to fit or select anything.
  The ORACLE sensitivity (§5e) uses label knowledge (which classes are present) and is reported only as an upper bound.
- Not touched: Med reserved test (spent), DAPlankton FlowCam reserve (sealed), SYKE 2022, source images (read-only).

## Cohorts and probabilities
- Sites: exactly the scored rows of run 099 `predictions.csv` (36,922 crops, 58 bins) and run 100 `predictions.csv`
  (8,647 crops, 71 bins). Swin/direct features from the cached `work/front/*.npz` (matched by member); library values
  recomputed with that run's `libworker.py` unchanged, from the same archive.
- Models: LIB-R4, LIB-R0, REF044, IMG090, IMG092 via `ev.predict_all` (097 evaluator, unchanged).
- **Gate:** argmax of the recomputed probabilities must equal the saved prediction for 100% of rows, for all 5 models at
  both sites. Otherwise the run stops.
- Development: the 9,598 Med development crops (run 096 inputs); gate: predictions equal run 096 / run 092 saved ones.

## Calibration (fitted on Med development only)
Logits z = log(clip(p, 1e-12)). Variants, all fitted by minimising development NLL (L-BFGS):
- TS: softmax(z / T).
- BCTS: softmax(z / T + b), b per class.
- VS: softmax(w ⊙ z + b), w, b per class.
Selection: day-grouped 5-fold CV over the 13 development days; the variant with the lowest out-of-fold NLL is chosen per
model; it is then refitted on all development crops and applied unchanged at both sites. The identity map ("raw") is the
"before" condition.

## EM prior re-estimation (Saerens 2002)
- Source prior π_s = development class frequencies (the calibration set's prior). Start π_t = π_s; iterate
  p_t(y|x) ∝ p_cal(y|x) π_t/π_s, π_t = mean p_t(y|x); stop at max |Δπ| < 1e-8 or 1,000 iterations. All 15 Med classes.
- Applied after the chosen calibration, (i) once per site (**primary**) and (ii) separately per IFCB bin (secondary).
- **ORACLE sensitivity:** EM with probabilities restricted (zeroed and renormalised) to the Med classes actually present
  among the site's scored labels. Upper bound only.

## Label-shift diagnostic before EM (BBSE, Lipton 2018)
Per model and site, from calibrated argmax predictions: development joint confusion C[i, j] = P(ŷ = i, y = j); target
predicted-label distribution q. Implied target prior: w = NNLS(C, q), π_BBSE ∝ w ⊙ π_s. Reported: q, π_BBSE, π_EM,
total-variation distance TV(π_BBSE, π_EM) and the NNLS residual ‖Cw − q‖₁.
Flag: **label shift plausible** if TV(π_BBSE, π_EM) ≤ 0.10 and residual ≤ 0.05; otherwise **implausible**. EM still runs
either way; the flag is reported next to the EM results.

## Metrics
- **Primary:** ECE, 15 equal-width bins, top-label confidence over the 15 Med classes (`ev.calibration` definition).
- **Secondary:** macro-F1 over the site's scored classes (as runs 099/100), accuracy, balanced accuracy (mean recall over
  scored classes), Brier, NLL, and per-bin Bray-Curtis abundance error: for each IFCB bin, BC between the true class
  proportion vector and the estimated one (mean posterior over the bin's crops); mean over bins. Classify-and-count BC
  is also reported.
- Predictions outside the mapped class set count as wrong (runs 099/100).
- Conditions per model × site: raw, calibrated, calibrated + EM (site), calibrated + EM (bin), ORACLE.
- **Intervals:** bin-clustered paired bootstrap, 2,000 draws, seed 42 (multinomial bin weights as run 099
  `bootstrap_diff`; the same draws for every metric) for each condition minus raw.

## Decision rule (kill rule from the roadmap)
- W3 calibration **passes** if, for LIB-R4, the primary pipeline (calibrated + EM per site) lowers ECE versus raw with the
  95% interval upper bound < 0 at **at least one** of the two outside sites.
- It **fails** (kill) if there is no such ECE gain at either site. Calibration-only is reported as secondary and does not
  rescue a failed primary.
- Macro-F1, abundance error and the other models are descriptive.

## Outputs
`run.py`, `libcache.py`, `metrics.json`, `REPORT.md`, `run_log.txt`, `work/` (library caches). Nothing outside this folder
is written.

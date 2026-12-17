# Run 129: route to an end-to-end glass box (amendment, 12 December 2026)

This amendment was written and committed before any number in this run was computed. Run 129 changes no model and adopts nothing. Every result is reported, whatever it shows.

**Question.** v3 uses the frozen Swin-T encoder in two places: the concept estimators, which predict 16 named measurements from Swin-T features, and the residual, four principal components of the Swin-T features left after regressing them on the named inputs. Run 129 asks two things:
- **M.** Can the four residual components be named? That is, are they mostly explained by per-crop measurements we already have?
- **C.** What does it cost to remove Swin-T from the prediction path entirely?

Label: post hoc, pool reused, measurement only. Every design choice was made on these 55 days.

## Fixed inputs

- **Pool:** the 55-day Med pool (36,983 crops, 15 classes), through run 121 `run.py inputs()`, read only. No `reserved_test` row and no file of run 097's reserved folder is read.
- **Read only:** runs 121, 122, 127 and 128. Their cache-writing helpers are not called. `morphoshift/` is not edited; run 122 records its code hashes.
- **Frozen v3 (M):** run 122 `v3_bundle.joblib`, loaded only after its SHA-256 matches `frozen.json`. It is our own file, written by run 122.

## M. Residual map (measurement)

**Residual scores.** The four components for every pool crop, through run 122 `head_matrix`, with these inputs:
- the inner cross-fitted full-data estimates (`work/est_full.npz`);
- the recorded direct inputs;
- the swap column and library values;
- `x8` (run 121 `work/x8.npz`).

This is in-sample for the residual's Ridge and PCA. That is acceptable, because M describes the components; it does not score a prediction.

**Candidate named measurements.** These are per-crop values computed from pixels by fixed code; no deep network is involved:
1. the full v1 measurement library before pruning (all columns of the step-3 library caches);
2. the 16 measured inputs (run 121 `measured_inputs.npz`);
3. FeaturesV2, the 236 numeric columns shipped with MedPlanktonSet. These are the dataset's own per-crop features; identifier and label columns are dropped as in run 127.

**Per component:**
- Spearman ρ with every candidate column, top 10 reported.
- Multivariate explainability: day-grouped 5-fold cross-validated R² (run 121 seed-42 folds) of a ridge regression (`RidgeCV`, standardised inputs, training-fold medians for missing values) from all candidate columns together to the component.
- The class profile: the mean of the component per class, in units of its pooled SD.
- The share of v3's term importance carried by residual terms, from the frozen EBM's `term_importances()`.
- A gallery (PNG): the 10 highest-scoring and 10 lowest-scoring pool crops, plus the 10 highest-scoring *C. curvisetus* crops.

**Reading rules, fixed now:**
- **Nameable:** cross-validated R² ≥ 0.80.
- **Partly nameable:** 0.50 ≤ R² < 0.80.
- **Unnamed:** R² < 0.50.
- A component **maps to one measurement** if its best single |ρ| ≥ 0.80.

## C. Cost of removing Swin-T from the prediction path

Run 121 seed-42 folds. Each variant is fitted as v3 is: the A4 EBM settings (`outer_bags` 16, `interactions` 10, `n_jobs` 4), three inner fits, A5 offsets chosen on the inner out-of-fold probabilities, then the outer fit. Each variant is also reported with the A10 layer, fitted on the same inner probabilities.

- **G1, no residual.** v3's inputs (Swin-T-estimated concepts, the swap, library) with 0 residual components. Swin-T remains only in the concept estimators. The concept estimates are run 121's `est_42_<k>.npz`, read only.
- **G2, end to end.** The 16 concept inputs are the measured values (arm A1b: no estimator, no swap), with 0 residual components. No Swin-T output enters any step. Every input is a per-crop measurement made by fixed code, and the head is the additive EBM with the A5 offsets.

Zero residual components are obtained in the run 129 process only, by replacing `arms.PCA` with a stub that returns no columns. The Ridge is still fitted, and its output is unused.

**Reported, seed 42, pooled out of fold:**
- macro-F1, accuracy and per-class F1 of G1, G1+layer, G2 and G2+layer;
- paired day-block bootstrap (2,000 draws, seed 42) against v3 (run 121 `oof_a8_42.csv`), v3.2 (`oof_a10_42.csv`), IMG092+A6 (`oof_a6_42.csv`) and R1 (run 127 `e2_R1_42.npz`).

**Headline cost of the end-to-end glass box:** v3.2 − (G2+layer), and v3 − G2.

noise03 is not scored, and adoption rules 1 to 6 are not applied, because nothing is adopted.

**Scheduling.** C starts after run 128 ends, with at most two EBM processes. G2 runs first. If the run must stop, the finished variants are reported and the missing ones are named.

## Not in this run

Replacing residual components by named measurements (G3) needs its own addendum after M is read. Post-hoc explanation of Swin-T itself (attribution maps on the old estimators) is an audit only; it changes no prediction and is not run here.

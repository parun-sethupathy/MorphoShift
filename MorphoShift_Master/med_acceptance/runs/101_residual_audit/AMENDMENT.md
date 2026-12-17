# Run 101: residual audit of the frozen LIB-R4 (amendment, 4 December 2026)

Written before any number in this run was computed. Plan: `research/ROADMAP_2026-12-04.md`, Phase A, workstream W2.
Definitions: `research/research_notes/Explainable plankton classifier roadmap/cbm_methods_gap_closing.md`, Q1.

## Status
- **Exploratory and development-only.** Nothing here is confirmatory; the Med development set informed earlier decisions.
- The frozen LIB-R4 (run 096 `models.joblib`, hashed in run 097 `frozen.json`) stays the model of record. No head used for any
  claim is refitted. Refits in metrics 3–5 are diagnostic only, on the 42 training days with day-grouped CV.
- The Med reserved test is spent and is not read. No `097_reserved_test/reserved*` file, no reserved crop, no sealed reserve,
  no SYKE 2022 data.

## Data
- Development: the 9,598 development crops as in run 096 (run 092 `clean_inputs.npz`, step3 `library_dev.npz`, recorded
  values from the run 008/026 caches), estimates from the frozen run 044 ensemble. Gate: LIB_R4, LIB_R4 intervened, LIB_R0
  and REF044 predictions must equal run 096 `predictions.csv` exactly, or the run stops.
- Training (for metrics 3–5): the 27,385 run 094 training crops, run 094 cross-fitted estimates (`assess`), step3 `library.npz`.
- Folds: `GroupKFold(5)` over the 42 training days (deterministic).
- Intervals: day-clustered paired bootstrap, 2,000 draws, seed 42 (run 042 `interval`, as `ev.paired`), 13 development days.

## Metrics and decision rules
All rules below are descriptive labels for the report, not promotion gates.

1. **Per-decision residual share** (run 096 definition: |residual-using terms| / |all terms|, summed over classes).
   Mean, 5/50/95/99th percentiles, mean per true class and per predicted class.
   **Residual-decisive rate:** share of crops whose LIB-R4 decision changes when (i) every term that uses a residual PC is
   removed from the additive score, (ii) the 4 PCs are set to their training mean.
   Rule: "residual is a minor channel" if mean share ≤ 10% (run 096 rule 5) **and** both decisive rates ≤ 10%.
2. **Intervention triplet** on development, Δ macro-F1 vs frozen LIB-R4 with day-clustered 95% interval (also accuracy):
   - C+: recorded values replace the 16 estimated inputs where recorded values exist (all 9,598). Must reproduce run 096's
     +2.05 within ±0.05; otherwise the difference is explained in the report.
   - C−: each crop's 16 estimated inputs replaced by the training class-mean vector (recorded values, run 094 cohort) of a
     uniformly drawn class other than its true class (`numpy.default_rng(42)`).
   - R−: the 4 residual PCs permuted across crops (`default_rng(42)`).
   - R0: the 4 PCs set to the training mean.
   Rule: "decisions run through named inputs" if C− drops macro-F1 by ≥ 20 pp **and** |R−| ≤ 5 pp (Zabounidis signature).
   **Intervention curve:** per crop, rank the 16 concepts by ensemble uncertainty (s.d. across the 3 frozen run 044 seeds,
   divided by the training IQR of that concept); replace the k most uncertain with recorded values, k = 0, 2, …, 16.
   Report macro-F1 per k and the normalised area under the curve (trapezoid over k/16, in macro-F1 points); a random-order
   curve (seed 42) is reported as a control. Rule: "uncertainty ordering is informative" if the uncertainty-ordered AUC
   exceeds the random-order AUC.
3. **Conditional information test** on the training days. Cross-fitted (GroupKFold 5), unweighted log-loss of
   `HistGradientBoostingClassifier(random_state=42)` (no class weights) on named inputs (46 = 23 estimated/direct + 23 library) versus named + 4 residual PCs (50). Training PCs come from
   the frozen ridge + PCA. ΔNLL (nats per crop, named minus named+residual) estimates I(R;Y | named); 95% interval from a
   day-clustered bootstrap of per-crop loss differences (2,000 draws, seed 42).
   Rule: "residual carries label information beyond the named inputs" if the interval lower bound > 0.
   **Leakage probe:** nonlinear R² (`HistGradientBoostingRegressor(random_state=42)`, cross-fitted, same folds) of each of the
   46 named inputs from the 4 PCs. Rule: "concept leakage into the residual" for any input with R² ≥ 0.10; report max and
   count.
4. **Benign-leakage tests** (Espinosa Zarlenga 2026), operational versions (the source gives no formula; these are the
   closest implementable versions and are labelled as such):
   - **Sufficiency:** the PCs raise performance over a shuffled-PC control. (a) Frozen model on development: LIB-R4 vs R−
     (from §2), passes if the interval lower bound > 0. (b) Training CV: k = 4 head with true PCs vs the same head refitted
     with PCs permuted across crops (seed 42), day-clustered interval over the 42 days; passes if lower bound > 0.
   - **Localisation:** for each of the 16 estimated concepts j, the single-concept intervention effect (recorded value for
     concept j only) on development, measured as Δ macro-F1 and as mean Δ log p(true class). Compared between LIB-R4 and
     LIB-R0 (same named inputs, no residual) and between LIB-R4 and LIB-R4 with PCs at training mean. Passes if Spearman
     ρ ≥ 0.7 between the per-concept effect vectors (log-probability version) for both comparisons.
5. **k-PC budget curve**, k = 0, 1, 2, 4, 6, 8, on the training days with the same 5 grouped folds: ridge + PCA refitted on
   each fold's fitting days (as step3 P6), EBM head trained on recorded named inputs + library + k PCs, assessed on held-out
   days with estimated inputs. Report grouped-CV macro-F1 and mean residual share per k. Diagnostic only.

## Outputs
`run.py` (and `devdata.py`), `metrics.json`, `REPORT.md`, `run_log.txt`. Nothing outside this folder is written.

## Addendum 1 (5 December 2026, 13:57): the pre-declared classifier of metric 3 diverged
Written **after** metric 3 was computed as declared above, and **before** the stabilised variant below was run. It is therefore
post hoc and is labelled so in the report.

- Observed: cross-fitted NLL of the declared `HistGradientBoostingClassifier(random_state=42)` was 2.93 nats (named) against
  2.78 for a prior-only predictor. A fold-by-fold diagnosis showed folds 1–3 behaving (held-out NLL 0.11–0.31) and folds
  4–5 diverging during boosting (internal validation loss falling to about 1.1, then ending between 16 and 93). The declared
  ΔNLL (+1.42, interval 0.016 to 3.34) mostly measures which input set diverged less. It stays in `metrics.json` as declared
  but is **not read as an estimate of I(R;Y | named)**.
- Stabilised variant, one setting, fixed now: the same classifier with `learning_rate=0.05, l2_regularization=1.0`, same
  inputs, folds, loss, interval and decision rule.
- Validity check, applied to both input sets in every fold: held-out NLL below the prior-only NLL of that fold, and final
  internal validation loss no more than 1.5 times its minimum. If any fold fails, metric 3 is reported as **inconclusive**; no
  further settings are tried.
- Also reported for the stabilised variant: held-out accuracy per fold and ΔNLL per fold.

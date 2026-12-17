# Run 095 · Should the class head train on recorded or estimated measurements?

Status: **design, awaiting approval.** Drafted 2 December 2026. It implements master context §7.2, step 3. Nothing has been fitted yet.

## Questions

Run 044's EBM is trained on **recorded** measurements and applied to **estimates** (the R→E policy). Run 094 showed that a head trained on cross-fitted estimates (E→E) scores 1.2–1.9 points higher on the training folds, which is consistent but below the materiality threshold. This run answers three questions before any candidate is built:

1. **Policy.** Which training input gives the best interpretable head: recorded, estimates, or both stacked? How many crops does each fix and break relative to run 044's policy?
2. **Intervention.** A concept model should improve when a user replaces a wrong estimate with the true value. Does an estimate-trained head still respond correctly when given recorded values, or does it lose that property?
3. **Leakage.** Do the estimation differences (estimate minus recorded) carry class information of their own? If they do, part of the E→E gain comes from unnamed image information passing through the "measurements". That would be a faithfulness risk, and it would point at what measurement repair should name.

## Data and folds (reused from run 094, no new estimates)

- **Cohort:** training role only, 27,385 crops over 42 days. Development and reserved crops are not fitted, selected or scored.
- **Splits:** both run-094 splits, each with its own cached cross-fitted estimates:
  - **S42:** `StratifiedGroupKFold` with seed 42, from `094_concept_information/cache/estimates.npz`.
  - **S44r:** the random 14/14/14 day split with seed 44, from `094_concept_information/seed44_random/cache/estimates.npz`.
- **Checks before fitting:** recheck the split hash, the run 094 code hash, both estimate caches and both fold assignments. Assert that every crop is assessed exactly once in each split.
- **Notation:**
  - R = the 23 recorded inputs.
  - E = the 16 cross-fitted estimates plus the same 7 direct pixel values.
  - D = E − R on the 16 learned measurements.
  - Fitting rows use inner out-of-fold estimates, and assessment rows use outer estimates, exactly as in run 094.

## Part A · Input policy (EBM with 3 interactions, cloned reference settings, inverse class-frequency weights)

| Policy | Head trained on | Note |
|---|---|---|
| **P_R** | R | Run 044's policy. It is refitted rather than loaded, so its predictions must match run 094's `R_ebm3` and `RE_ebm3` exactly. That doubles as a reproducibility check |
| **P_E** | E | Matches run 094's `E_ebm3`, which is also checked for an exact match |
| **P_M** | R and E stacked (each crop twice, each copy at half weight) | New: one head that has seen both exact and estimated values |

Each policy is assessed on three input views of the same assessment crops. Only predictions are made here; nothing is refitted.

| View | Inputs | Meaning |
|---|---|---|
| **est** | E | Normal use |
| **full** | R | Every learned measurement corrected to its recorded value (a full intervention) |
| **top4** | E, with the 4 most important learned measurements replaced by recorded values | A realistic partial intervention. The 4 come from run 094's permutation ranking among the 16 learned inputs: MinorAxisLength, Solidity, half_turn_asymmetry_over_span, Eccentricity. The list is fixed now |

**Outputs:**
- Macro-F1, accuracy and per-class F1 for every policy × view × split.
- Fixes and breaks against P_R on the est view, per class and per fold. A fix is wrong under P_R and right under the candidate; a break is the reverse.
- For each policy, intervention fixes and breaks for est → full and est → top4.

## Part B · Information in the estimation differences

| Arm | Inputs (39) | Heads |
|---|---|---|
| **R+D** | R plus D | Flexible HistGradientBoosting (run 094 settings, iteration count chosen on inner fold 0) and EBM with 3 interactions |
| **R+D̃** | R plus D with rows shuffled, separately within the fitting portion and within the assessment portion | Same heads, with shuffle seeds 0, 1 and 2 |

The shuffled arm keeps the D values' overall distribution but breaks their link to each crop. Any gain of R+D over R+D̃ is class information carried by the estimation differences themselves. The reference R-only heads are the run 094 `R_flexible` and `R_ebm3` predictions, used for context only.

## Uncertainty

- Paired station-day bootstrap: 2,000 draws with seed 42, the same as run 094, computed separately per split.
- Per-fold values are reported for every gap.
- For Part B, the gap is computed against each of the three shuffles, and the decision uses the **smallest** of the three.

## Decision rules (fixed before fitting)

**Policy (Part A).** P_E or P_M qualifies for the later candidate comparison only if all four of these hold:
1. On the est view it beats P_R by at least **1.0** macro-F1 point with a paired lower bound above 0, **on both splits**.
2. It has more fixes than breaks against P_R, pooled over both splits.
3. Its full-intervention view has more fixes than breaks against its own est view, on both splits. A head that gets worse when given true values fails this.
4. Its top4 view is no worse than its est view by more than 0.5 points on either split.

If both qualify, the higher mean est score across the two splits wins. If they are within 0.25 points, P_E wins because it is simpler. If neither qualifies, P_R stays as the policy, and later candidates train on recorded values as run 044 did.

**Leakage (Part B).** The R+D minus R+D̃ gap (the minimum over the three shuffles), per head family:
- **Material** if at least 2.0 points with a lower bound above 0 on both splits. The estimates then carry unnamed image information. Any estimate-trained policy must report this in its interpretability claims, and measurement repair should try to name what D carries (Part B's per-measurement importance shows where).
- **Present** if at least 1.0 point with a lower bound above 0 on both splits. This is reported as a caveat.
- **Absent** otherwise. Estimate-trained gains are then read as the head adapting to estimation noise, not as leakage.

None of these outcomes scores development data. The development comparison stays with the candidate promotion step (§7.2 step 9).

## Extra outputs for measurement repair (no decision attached)

- Permutation importance of the 16 D columns in the R+D flexible head (5 repeats, on assessment folds), showing which measurements' estimation differences carry class information.
- The fix and break counts per class for P_E vs P_R. These show where estimate training helps, for example the Chaetoceros classes that failed in run 094.

## Compute

- **Per split and fold:**
  - 3 policy EBMs;
  - 1 + 3 flexible heads (R+D and its three shuffles);
  - 1 + 3 EBMs on 39 inputs.
- **Total:** 6 split-folds × (7 EBMs + 4 flexible heads). From run 094 timings, that is about 40 s per EBM and 3 minutes per flexible head on 39 inputs, so **about 1.5–2 hours on the CPU**. There is no logistic head and no image-feature arm, so the slow SAGA fits do not recur.
- **GPU:** not needed.
- **Interruptions:** caching and atomic saves work as in run 094, so an interrupted run resumes where it stopped.

## Safeguards and outputs

- **Files:** `config.json` (hashes, both splits, settings, `development_scored: false`, `reserved_test_evaluated: false`), `predictions.csv` (per crop, per split, per policy and view), `metrics.json`, `REPORT.md`.
- **Exact-match gate:** the P_R and P_E est predictions must equal run 094's `RE_ebm3` and `E_ebm3` exactly, and the P_R full-view predictions must equal `R_ebm3`. Any mismatch stops the run before Part B.
- **Rerun check:** `--verify` must reproduce `predictions.csv` exactly.

## Known limits

- These are training-role diagnostics only. A qualifying policy is a candidate ingredient, not a promoted model.
- The stacked policy doubles the rows but not the information. Its half weights keep the class balance equal to the other policies.
- The shuffle keeps D's overall distribution but also breaks D's correlation with R. A gap can therefore partly reflect D being informative only in combination with R, which still counts as information carried by the estimates. A within-class shuffle is deliberately not used, because it would keep D's class information.
- The top-4 list comes from run 094's recorded-input head. A different head could rank the measurements differently.
- The EBM settings are still inherited from run 044's earlier selection.

# Run 095 · Should the class head train on recorded or estimated measurements?

Date: 2 December 2026. This run implements master context §7.2, step 3, following `DESIGN.md` (approved on 2 December). It used the training role only: 27,385 crops over 42 days, on both run-094 splits (S42 stratified, S44r random days). It reused run 094's cross-fitted estimates. No development or reserved crop was fitted, selected or scored.

## Result in one line

**Keep training the class head on recorded values (P_R, run 044's policy).** Estimate-trained heads score 1.2–1.9 points higher on estimates. However, they get **worse** when given true values, so they fail the intervention requirement. The estimation differences carry a small amount of class information of their own (leakage "present", 1.2–1.7 points, not material).

## Part A · Policy

All three policies are EBMs with 3 interactions. Values are pooled out-of-fold macro-F1.

| Policy · view | S42 | S44r |
|---|---:|---:|
| P_R (recorded-trained) · estimates | 87.65 | 86.89 |
| P_E (estimate-trained) · estimates | 88.83 | 88.76 |
| P_M (stacked) · estimates | 88.95 | 88.31 |
| P_R · all 16 values replaced by recorded | 88.57 | 88.44 |
| P_E · all 16 replaced | **83.56** | **83.80** |
| P_M · all 16 replaced | 88.05 | 87.84 |
| P_R · top 4 replaced | 89.06 | 88.76 |
| P_E · top 4 replaced | 88.68 | 88.60 |
| P_M · top 4 replaced | 89.49 | 89.27 |

**Against P_R on estimates** (paired day bootstrap, 2,000 draws):

| Candidate | Split | Gain, points (95% interval) | Per fold | Fixes / breaks |
|---|---|---|---|---|
| P_E | S42 | 1.18 (0.27 to 2.76) | 1.73 / 2.80 / 0.47 | 957 / 653 |
| P_E | S44r | 1.87 (1.13 to 3.13) | 0.63 / 2.29 / 3.52 | 1,044 / 577 |
| P_M | S42 | 1.30 (0.59 to 2.50) | 2.04 / 2.50 / 0.50 | 667 / 364 |
| P_M | S44r | 1.41 (0.83 to 2.35) | 0.92 / 1.74 / 2.25 | 674 / 354 |

**Intervention:** each policy's replaced view against its own estimates view, as points (95% interval) and fixes / breaks.

| Policy | All 16 replaced, S42 | All 16 replaced, S44r | Top 4 replaced, S42 | Top 4 replaced, S44r |
|---|---|---|---|---|
| P_R | +0.92 (−0.12 to 2.29), 1,187 / 1,057 | +1.55 (0.33 to 3.00), 1,324 / 1,111 | +1.41 (0.74 to 2.59), 904 / 587 | +1.87 (1.08 to 2.87), 1,015 / 571 |
| P_E | **−5.27** (−6.99 to −4.71), 1,037 / 2,548 | **−4.97** (−7.01 to −4.07), 1,092 / 2,609 | −0.14, 773 / 873 | −0.16, 771 / 850 |
| P_M | −0.89 (−2.10 to 0.02), 986 / 1,301 | −0.47 (−1.51 to 0.19), 1,010 / 1,305 | +0.54, 726 / 590 | +0.96, 757 / 527 |

### Decision against the pre-declared rules

| Rule | P_E | P_M |
|---|---|---|
| Gain ≥ 1.0 with lower bound above 0 on both splits | pass | pass |
| More fixes than breaks against P_R | pass (2,001 / 1,230) | pass (1,341 / 718) |
| All-16 intervention has more fixes than breaks | **fail** | **fail** |
| Top-4 intervention no more than 0.5 points worse | pass | pass |
| **Qualifies** | **no** | **no** |

**Chosen policy: P_R.** Later candidates keep training the head on recorded values, as run 044 does.

**Why the estimate-trained heads fail.** P_E learns the estimator's systematic errors. When it is given true values it breaks 2.5 crops for every one it fixes, losing about 5 points. That defeats a concept model's main promise: a user correcting a measurement should help, not hurt. P_M softens this but still does not improve under correction. P_R behaves as a concept model should. Correcting just the 4 most important measurements gives it +1.4 to +1.9 points, which takes it to 89.06 / 88.76. That matches P_E's uncorrected score.

**Where P_E helps** (fixes / breaks against P_R, S42 then S44r):
- Gains: Centric diatoms (184/6, 142/21), Leptocylindrus (119/44, 141/50), Chaetoceros curvisetus (57/17, 84/29), Chaetoceros spp. (363/246, 323/229).
- Losses: Proboscia/Rhizosolenia (45/128, 54/80), Scrippsiella (0/38, 3/17).

## Part B · Information in the estimation differences (D = estimate − recorded)

| Head | Split | R+D | R+shuffled D (3 seeds) | Gap vs worst shuffle (95% interval) |
|---|---|---:|---|---|
| Flexible | S42 | 92.23 | 91.01 / 90.92 / 91.04 | 1.20 (0.91 to 1.86) |
| Flexible | S44r | 90.81 | 89.56 / 89.64 / 89.52 | 1.17 (0.75 to 1.54) |
| EBM-3 | S42 | 89.97 | 88.48 / 88.48 / 88.51 | 1.46 (1.07 to 2.27) |
| EBM-3 | S44r | 89.81 | 88.15 / 88.24 / 88.17 | 1.57 (1.17 to 2.51) |

**Leakage verdict: "present" for both heads.** Every gap is at least 1.0 with a lower bound above 0 on both splits, but none reaches 2.0. The estimates carry roughly 1.2–1.6 points of class information that the recorded values don't. That is unnamed image information passing through the measurement slots. This is the likely source of P_E's gain, and of its dependence on estimation errors.

**Which differences carry it** (permutation drop in the R+D flexible head, in points; all are small individually):

| Measurement | S42 | S44r |
|---|---:|---:|
| D_half_turn_asymmetry_over_span | 0.45 | 0.81 |
| D_Solidity | 0.48 | 0.49 |
| D_MinorAxisLength | 0.34 | 0.52 |
| D_numBlobs | 0.28 | 0.30 |

The same three measurements (half-turn asymmetry, solidity, minor axis) also rank among the most important recorded inputs. The image regressor appears to encode extra shape information there beyond what the published values hold. These are the first places measurement repair should look for a nameable concept.

## What this means for the campaign

1. **The head policy is settled: recorded-trained (P_R).** The 1–2 point gain from estimate training is real but comes with broken interventions and mild leakage. Neither is acceptable for an interpretable model.
2. **Measurement-set repair is next** (the material information gap from run 094). Targets:
   - chain and colony structure, for the Chaetoceros, Leptocylindrus and Proboscia failures;
   - richer shape around half-turn asymmetry, solidity and minor axis, where the estimates hold unnamed information.
3. **Encoder adaptation (step 4) stays deprioritized.** Estimation error was not material in run 094. Here, under P_R, correcting values gains only 0.9–1.9 points.

## Safeguards and reproducibility

- **Exact-match gate:** on all 6 split-folds, the refitted P_R and P_E reproduced run 094's `RE_ebm3`, `R_ebm3` and `E_ebm3` predictions exactly.
- **Rerun check:** `run.py --stage analyze --verify` reproduced `predictions.csv` exactly. It re-checks the analysis from cached predictions only and does not refit any model.
- **Runtime:** 76 minutes in total, under the design's 1.5–2 hours. Only the CPU was used.
- **Log:** contains the harmless Windows joblib `resource_tracker` KeyError.
- **Limit:** the stacked policy's EBM uses internal bagging, so the R copy and the E copy of the same crop can land on opposite sides of the EBM's internal validation split. This affects only P_M's internal early stopping, and P_M did not qualify.
- **Data scored:** none from development or the reserve.

## Files

- `DESIGN.md`, `run.py`
- `config.json`, `metrics.json` (both splits, plus the decision), `predictions.csv` (per crop, per split, every policy, view and arm)
- `cache/`
- `run_log.txt`, `verify_log.txt`

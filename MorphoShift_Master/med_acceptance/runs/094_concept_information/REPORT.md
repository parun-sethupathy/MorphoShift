# Run 094 · Where does the concept model lose accuracy?

Date: 2 December 2026. Implements master context §7.2, step 2, following `DESIGN.md`. Training role only: 27,385 crops over 42 station-days. No development or reserved crop was fitted, selected or scored.

Status: **complete; decision final.** The pre-declared seed-44 repeat first reproduced the seed-42 folds exactly. With the user's approval, it was rerun as a genuine repeat on a random day split (see "Repeat").

## Scores (pooled out-of-fold, training role)

| Arm · head | Macro-F1 | Accuracy | Per outer fold (macro-F1) |
|---|---:|---:|---|
| I · sparse logistic | 95.23 | 96.05 | 95.38 / 94.22 / 92.49 |
| I · flexible | 94.82 | 96.14 | 93.33 / 94.16 / 92.83 |
| R · flexible | 91.30 | 92.31 | 89.64 / 89.69 / 90.80 |
| E · flexible | 91.03 | 92.74 | 89.40 / 90.76 / 89.54 |
| E · EBM, 3 interactions | 88.83 | 88.79 | 88.40 / 85.74 / 87.23 |
| E · EBM, 0 interactions | 88.60 | 88.40 | 88.35 / 85.39 / 87.01 |
| R · EBM, 3 interactions | 88.57 | 88.15 | 88.23 / 84.57 / 87.94 |
| R · EBM, 0 interactions | 88.37 | 87.90 | 88.05 / 84.42 / 87.68 |
| E · sparse logistic | 89.13 | 89.25 | 90.69 / 86.47 / 85.91 |
| R→E · EBM, 3 interactions (run 044 policy) | 87.65 | 87.68 | 86.67 / 82.94 / 86.75 |
| R · sparse logistic | 86.66 | 86.21 | 86.17 / 81.01 / 86.06 |

These are training-role cross-validation scores. They are not comparable with the development scores of runs 044 or 090.

## Gaps

Paired station-day bootstrap over 42 days, 2,000 draws, seed 42. "Material" means a gap of at least 2.0 points with a lower bound above 0. "Near" means within ±1 point of 2.0.

| Gap | Points | 95% interval | Material | Near |
|---|---:|---|---|---|
| Information, flexible (I − R) | 3.52 | 2.49 to 5.01 | yes | no |
| Information, logistic (I − R) | 8.56 | 7.11 to 13.50 | yes | no |
| Estimation, flexible (R − E) | 0.26 | −0.96 to 1.14 | no | no |
| Estimation, EBM-3 (R − E) | −0.26 | −1.41 to 0.63 | no | no |
| Estimation, logistic (R − E) | −2.47 | −5.45 to −1.30 | no | no |
| Capacity on R (flexible − EBM-3) | 2.73 | 1.91 to 4.94 | yes | **yes** |
| Capacity on E (flexible − EBM-3) | 2.21 | 1.32 to 4.44 | yes | **yes** |
| Interactions on R (EBM-3 − EBM-0) | 0.20 | 0.05 to 0.48 | no | no |
| Interactions on E (EBM-3 − EBM-0) | 0.23 | 0.08 to 0.54 | no | no |
| Policy preview (E EBM-3 − R→E EBM-3) | 1.18 | 0.27 to 2.76 | no | **yes** |
| Total, run 044 style (I logistic − R→E EBM-3) | 7.58 | 6.01 to 11.36 | yes | no |
| Total, matched (I logistic − E EBM-3) | 6.40 | 5.31 to 9.08 | yes | no |

Per-fold values for the near-threshold gaps, computed from the per-fold scores above:

| Gap | Fold 0 | Fold 1 | Fold 2 |
|---|---:|---:|---:|
| Capacity on R | 1.41 | 5.12 | 2.86 |
| Capacity on E | 1.00 | 5.02 | 2.31 |
| Policy preview | 1.73 | 2.80 | 0.48 |

Fold 1 (18 days, 7,603 crops) drives most of the capacity gap.

## What the gaps say

1. **Estimation error is not the bottleneck.** Exact recorded measurements do no better than the cross-fitted estimates with the flexible head or the EBM. With the sparse logistic head the estimates do better, probably because the regressor smooths noisy published values. Encoder adaptation (step 4) targets a gap this run does not find.
2. **The named measurements are missing class information.** Even a flexible head on exact values stays 3.5 points below the same head on image features. This is the largest material gap. Encoder adaptation can't close it.
3. **The EBM head leaves about 2–3 points unused.** The gap is material by the rule but close to the threshold and uneven across folds. Its pairwise interactions add only about 0.2 points, so more pairwise terms alone are unlikely to recover this.
4. **Training the head on estimates instead of recorded values gains about 1.2 points.** This is not material, but it is consistently positive (lower bound 0.27) and is step 3's subject.

## Where the information sits

Permutation importance in the flexible R head, as the macro-F1 drop in points (mean of 3 folds, 5 repeats each):

| Measurement | Drop |
|---|---:|
| contrast_quarter_turn_difference | 15.31 |
| MinorAxisLength | 10.83 |
| grid_edge_alignment | 9.27 |
| Solidity | 8.89 |
| half_turn_asymmetry_over_span | 6.84 |
| Eccentricity | 4.44 |
| Area | 4.40 |
| FeretDiameter | 2.86 |
| All other 15 inputs | under 2 each |

Estimation quality of the 16 learned measurements (mean absolute error divided by IQR, and R²): the best are FeretDiameter (0.114, 0.93), Area_over_PerimeterSquared (0.123, 0.90) and Area (0.147, 0.91). The worst are mirror_asymmetry_over_span (0.424, 0.54), half_turn_asymmetry_over_span (0.364, 0.72) and numBlobs (0.326, 0.64). Of these, only half_turn_asymmetry is also important. Seed spread is small for every measurement (0.04–0.10 IQR). The full per-class table is in `metrics.json`.

## Classes where the concept model falls short (macro-F1 per class)

| Class | I logistic | E EBM-3 | R→E EBM-3 | R flexible | E flexible |
|---|---:|---:|---:|---:|---:|
| Chaetoceros curvisetus / pseudocurvisetus | 75.44 | 45.69 | 44.51 | 56.64 | 58.95 |
| Proboscia / Rhizosolenia | 89.90 | 76.25 | 79.13 | 83.52 | 77.75 |
| Leptocylindrus spp. | 94.67 | 83.00 | 82.69 | 86.77 | 85.69 |
| Chaetoceros spp. | 96.00 | 87.18 | 86.07 | 92.41 | 93.86 |

Chaetoceros curvisetus loses about 30 points against image-only, and even the flexible head on exact values only reaches 57. This is the clearest case of missing information.

## Repeat

The design requires repeating the outer split with seed 44 when a decision gap is near the threshold. Three gaps were near, so the repeat was run on the R and E arms. The I arm was skipped because no near gap uses it and its fits take about 2.5 hours.

**First attempt (`seed44/`): no evidence.** It produced exactly the same folds, estimates and predictions as seed 42. sklearn's `StratifiedGroupKFold` sorts groups by the spread of their class counts, and `shuffle` only reorders groups with equal spread. With 42 distinct days there are no ties, so the seed has no effect.

**Genuine repeat (`seed44_random/`), approved by the user on 2 December.**
- **Assignment:** the 42 days were shuffled with `numpy default_rng(44)` and dealt into 3 folds of 14. A draw was kept only if every assessment fold had all 15 classes and 20–45% of crops. The first draw was accepted.
- **Assessment portions:** 8,678, 12,241 and 6,466 crops. Inner folds are unchanged (seed 43). The days in each fold are listed in its `config.json`.

| Gap | Seed 42 (stratified) | Seed 44 (random days) |
|---|---|---|
| Estimation, flexible (R − E) | 0.26 (−0.96 to 1.14) | −0.07 (−0.83 to 0.74) |
| Estimation, EBM-3 (R − E) | −0.26 (−1.41 to 0.63) | −0.33 (−1.33 to 0.45) |
| Estimation, logistic (R − E) | −2.47 (−5.45 to −1.30) | −2.78 (−4.29 to −2.04) |
| Capacity on R | 2.73 (1.91 to 4.94), material | 1.84 (1.14 to 3.89), not material |
| Capacity on E | 2.21 (1.32 to 4.44), material | 1.58 (0.78 to 3.54), not material |
| Interactions on R / E | 0.20 / 0.23 | 0.35 / 0.27 |
| Policy preview | 1.18 (0.27 to 2.76) | 1.87 (1.13 to 3.13) |

On the repeat, the per-fold capacity gap on R was 5.44 / 1.42 / 4.11. Head macro-F1: R flexible 90.28, E flexible 90.35, R EBM-3 88.44, E EBM-3 88.76, R→E EBM-3 86.89.

## Decision (final)

By the rules fixed before fitting, read across both splits:

- **Information gap: material (3.52 points, lower bound 2.49; not near the threshold).** Measurement-set repair comes first, under a new design. Candidates are additional published V2/V4 features, a count or colony concept (chain-forming genera dominate the failures), and better shape descriptors. Encoder adaptation alone cannot close this gap.
- **Estimation gap: not material on either split.** Exact values never beat the estimates by a meaningful amount. Step 4 (encoder adaptation) moves down the queue and should only return if a later measurement set changes this.
- **Capacity gap: borderline, not robustly material.** It was 2.7 points (material) on one split and 1.8 (not material) on the other, and positive on both. The EBM leaves about 2 points unused, and pairwise interactions recover only about 0.2–0.35 of them. Head redesign is a secondary item, to be considered after measurement repair.
- **Policy preview: not material, but consistently positive.** It was 1.2 and 1.9 points, with lower bounds above 0 on both splits. Step 3 (training the head on cross-fitted estimates rather than recorded values) stays next, as planned, because it is cheap.

**Next work:** step 3 runs first, reusing this run's `cache/estimates.npz`. Measurement-set repair follows under a new design. Head redesign comes after that, if still needed.

## Reproducibility and runtime

- `run.py --stage analyze --verify` reproduced the seed-42 `predictions.csv` exactly three times: before adding `--outer-seed`, after adding it, and after adding `--split`. Note that this only checks the analysis from cached predictions. It does not refit any model.
- Total fitting time was about 4 hours, against "a few hours" in the design. The image-only L1 SAGA logistic took 50, 39 and 92 minutes on the three folds (10 fits each, single core). The user chose to keep it as designed.
- Run 094 was paused and resumed once, and the cache was reused. The code changes made during the run (text-typed cache arrays, atomic saves, the `--outer-seed` and `--split` options) do not affect any seed-42 fitted result.
- The genuine repeat took 40 minutes.
- The log contains the harmless Windows joblib `resource_tracker` KeyError, and an interpret warning that pairwise terms cannot be visualized for multiclass models.

## Files

- `DESIGN.md`: the approved design.
- `run.py`: the code. Use `--stage all`, `--verify` or `--outer-seed`.
- `config.json`, `metrics.json`, `predictions.csv`: the seed-42 results.
- `cache/`: cross-fitted estimates and per-fold predictions.
- `seed44/`: the first repeat attempt. It is identical to seed 42 and is kept as evidence.
- `seed44_random/`: the genuine repeat, with its own `config.json`, `metrics.json`, `predictions.csv` and `cache/`.
- `run_log_part1.txt`, `run_log.txt`, `verify_log*.txt`, `seed44_log.txt`, `seed44_random_log.txt`: logs.

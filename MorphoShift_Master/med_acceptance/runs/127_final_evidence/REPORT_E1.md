# Run 127 E1: daily class-mix error and the like-for-like image-head gap

**Protocol.** `AMENDMENT.md` section E1, committed in `6226aa2` before any number. This is a measurement only; no model changes. Numbers are in `metrics_e1.json` and the code in `run_e1.py`. The desktop recomputed C1 and C2 with independent pandas code from `oof_a10_<seed>.csv`, and both seeds match to 4 decimals.

## Class mix of each day (55 days, out-of-fold)

Mean L1 is the per-day L1 distance between the estimated and the true 15-class mix, averaged over days. It ranges from 0 to 2; 0.02 equals 1 percentage point of total variation. "Median r" is the median over classes of the Pearson correlation across days between the estimated and true daily proportion.

| Estimator | Seed 42 mean L1 | Seed 42 median r | Seed 44 mean L1 | Seed 44 median r |
|---|---:|---:|---:|---:|
| C1, v3 classify-and-count | 0.082 | 0.996 | 0.110 | 0.995 |
| C2, v3.2 classify-and-count | 0.068 | 0.999 | 0.112 | 0.999 |
| C3, v3.2 per-day EM prior (α from inner folds) | 0.688 | 0.808 | 0.711 | 0.778 |
| C3b, unshrunk EM (α = 0) | 0.109 | 0.999 | 0.113 | 0.999 |
| C4, IMG092+A6 classify-and-count | 0.058 | 0.999 | 0.044 | 0.999 |
| C5a, IMG092 + A10 layer, classify-and-count | 0.026 | 1.000 | not run | not run |
| C5b, IMG092+A6 + A10 layer (layer fitted without A6) | 0.040 | 1.000 | not run | not run |
| C6, training mix (null) | 1.330 | 0.057 | 1.352 | −0.209 |

Paired comparisons of mean L1. The interval is from the day bootstrap: 2,000 draws, seed 42, percentile.

| Comparison | Seed 42 | Seed 44 |
|---|---|---|
| **Primary: C2 − C4** | +0.010 (−0.034 to +0.042); C2 better on 10 of 55 days | +0.068 (+0.031 to +0.116); 8 of 55 |
| C2 − C1 | −0.014 (−0.039 to +0.007) | +0.002 (−0.028 to +0.039) |
| C3 − C2 | +0.621 (+0.464 to +0.790) | +0.600 (+0.437 to +0.767) |
| C3b − C2 | +0.041 (+0.009 to +0.089) | +0.001 (−0.027 to +0.025) |
| C2 − C5a | +0.042 (+0.024 to +0.063) | not run |
| C2 − C5b | +0.027 (−0.021 to +0.064) | not run |

**Reading, by the declared rule.** The non-inferiority reading needs the upper bound of C2 − C4 to be below +0.02. That fails at both seeds: +0.042 at seed 42 and +0.116 at seed 44. v3.2's daily class mix is therefore **not shown to be within 1 point of total variation of the image head's**. At seed 44 it is worse by 3.4 points of total variation on average, with an interval that excludes zero.

**What the numbers do show:**
- **Daily dynamics are tracked.** Every classify-and-count estimator has a median per-class correlation with the true daily proportions of 0.996 or higher. So v3.2 counts follow the daily dynamics about as well as the image head's do. The absolute error is larger: a mean of 3.4 to 5.6 points of total variation per day, against 2.2 to 2.9 for the image head.
- **The A10 prior is not a class-mix estimate.** It shrinks toward the training mix with α = 25 to 400 pseudo-crops, which helps classification and badly biases the day mix (C3 L1 0.69). Unshrunk EM (C3b) is no better than counting v3.2's predictions. The paper must not describe A10's priors as abundance estimates; counts come from predictions.
- **The adaptation also helps the image head.** C5a has the lowest error of all estimators.

## Like-for-like accuracy gap (seed 42)

| Model | Macro-F1 | Accuracy |
|---|---:|---:|
| v3 (C1) | 93.80 | 94.82 |
| v3.2 (C2) | 94.47 | 95.36 |
| IMG092 | 96.44 | 97.00 |
| IMG092 + A10 layer (C5a) | 97.27 | 97.88 |
| IMG092+A6 (C4) | 97.11 | 97.57 |
| IMG092+A6 + A10 layer (C5b) | 97.53 | 98.09 |

Day-bootstrap intervals (macro-F1 points):
- C5a − IMG092 = +0.83 (+0.40 to +1.80);
- C5b − C4 = +0.43 (+0.03 to +1.32).

So the same per-day layer improves the image head as well. The gap between the two models after each receives its own layer:
- C5b − v3.2 = 3.07 (2.54 to 4.30);
- C5a − v3.2 = 2.80 (2.25 to 4.06).

The 2.64-point gap (C4 − v3.2, 2.10 to 3.55) compares an adapted model with an unadapted one. **The like-for-like gap is 2.80 to 3.07,** against 3.31 before adaptation (v3 to IMG092+A6). Per-day adaptation is a general add-on, not a property of the glass-box model, and the paper must say so.

## Limits

- C5 exists for seed 42 only, because inner image-head files exist only there.
- C5b's layer was fitted on IMG092 inner probabilities without the 8-view averaging. That mismatch was declared in advance; C5a has none.
- These are cross-validation numbers over the 55 pool days, which were used to design both models.

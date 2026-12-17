# Run 104: head comparison (training days only)

Feature set: LIB-R4. `GroupKFold(5)` over 42 days, 27,385 crops. Declared in `AMENDMENT.md` before any number.

| Head | CV macro-F1 | Accuracy | Δ vs EBM-3 [95%] | Positive folds |
|---|---|---|---|---|
| EBM, 3 interactions (current) | 91.44 | 91.96 | — | — |
| EBM, 10 interactions | 91.64 | 92.23 | +0.21 [+0.07, +0.40] | 4/5 |
| NA2M (10 pairs, PyTorch) | 91.85 | 92.58 | +0.42 [-0.04, +1.05] | 5/5 |

**Verdict:** keep EBM with 3 interactions (rule: a rival must gain at least +1.0 macro-F1 with at most 2-way terms).

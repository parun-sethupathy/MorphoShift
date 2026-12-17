# Run 104: head comparison, W4 (amendment, 5 December 2026, written about 20:25 IST)

Written before any number of this run was computed, and before the run 103 ablation was run.

## Data and folds
The 27,385 run 094 training crops, `GroupKFold(5)` over the 42 days, run 103 fold construction (fit on recorded values,
assess on estimates; per-fold library fill, Ridge and PCA(4) residual). No development, reserved or external crop.
**Feature set:** LIB-R4 v2 (run 103 selected set) if run 103 passes its kill rule, otherwise LIB-R4.

## Heads
1. **EBM-3** (current): `pilots.ebm`, 3 interactions. Its predictions are those of the matching run 103 configuration.
2. **EBM-10**: the same estimator and weights with `interactions=10`.
3. **NA2M** (neural additive model, at most 2-way), plain PyTorch on the local GPU: one MLP (1-32-32-15, ReLU) per input
   plus one MLP (2-32-32-15) per feature pair, logits = bias + sum of term outputs. The pairs of a fold are the 10 pairs
   EBM-10 selected on that fold's fitting days. Inputs standardised with fitting-portion statistics and clipped to +/-10 sd.
   Inverse class-frequency weighted cross-entropy, AdamW (lr 3e-3, weight decay 1e-4), cosine schedule, batch 512, seed 42.
   Epoch count: 15% of the fitting days (`GroupShuffleSplit`, seed 42) are held out, at most 60 epochs, the epoch with the
   best held-out macro-F1 is chosen, then the net is refitted on all fitting days for that many epochs. No other tuning.

NODE-GAM is not installed in the venv and is not installed for this run.

## Rule
Switch heads only if a rival gains >= +1.0 CV macro-F1 over EBM-3 (terms at most 2-way, which both rivals satisfy by
construction). If both do, take the larger gain. Gains carry a day-clustered bootstrap interval (2,000 draws, seed 42).

## Outputs
`run.py`, `metrics.json`, `REPORT.md`, `run_log.txt`, `work/`.

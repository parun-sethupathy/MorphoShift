# Run 094 · Status

Status as of 2 December 2026, 19:05: **complete.** The decision is final, and the details are in `REPORT.md`.

- **Seed 42:** all 33 heads, the gap analysis and the reproducibility check (which passed) are done.
- **Repeat:** the first seed-44 attempt (`seed44/`) gave identical folds. The user approved a genuine random-day repeat, and it is done (`seed44_random/`).
- **Next:** step 3 of the master context, the input-policy comparison. It reuses `cache/estimates.npz`.

To rerun the analysis check:

```powershell
Set-Location -LiteralPath 'C:\Users\prune\OneDrive\Desktop\Project II CBM\MorphoShift_Master\med_acceptance\runs\094_concept_information'
& '..\..\..\prelock\.venv\Scripts\python.exe' -B run.py --stage analyze --verify
```

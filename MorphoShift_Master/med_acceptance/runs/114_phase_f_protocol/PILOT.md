# PILOT: timings for Phase F (run 114, 6 December 2026)

Wall-clock only. Script `pilot.py`, raw numbers `work/pilot.json`. 200 crops drawn at random (seed 114) from the 27,385 run 094 training crops; no development, reserved or external crop was read. No score or accuracy was computed and no weight was saved. Machine: RTX 4050 laptop GPU (6 GiB), shared with other sessions that were idle at the time; the library ran in one process.

## (a) One augmented view through the front end and library (200 crops)

The view is the run 044 noise03 recipe (Gaussian noise, SD 0.03) applied to the grayscale crop, then the frozen v1 library (`library.measure`) plus the run 103 v3 families (`measure_v3`), then the Swin-T stage 1 to 3 encoder (`features[:6]`, mean pooled) that feeds the estimators.

| Step | Seconds per crop |
|---|---|
| Decode from the zip (cold) | 0.0084 |
| Perturb (noise) | 0.0020 |
| Library v1 + v3, one process | 1.054 |
| Swin stage 1 to 3 encode incl. padding and resize, batch 32 | 0.0226 |

The library dominates. Earlier full passes in this project used a 4-process pool: run 103 took 2,671 s for the 27,385-crop noise03 cache (0.098 s per crop) and 3,954 s for the clean cache (0.144 s per crop). The pilot single-process figure divided by 4 gives 0.26 s per crop, about 2.7 times slower than the noise03 pass, so the pilot is pessimistic (cold start, other work on the machine). Projections below give both.

| Cost of one extra view over all 27,385 crops | Optimistic (run 103 noise03 pass) | Pessimistic (pilot / 4) |
|---|---|---|
| Library | 45 min | 2.0 h |
| Swin encode (not backbone dependent for F2) | 10 min | 10 min |
| Total | about 55 min | about 2.2 h |

## (b) Swin-T fine-tune step, last stages (50 forward and backward steps, batch 8)

Stage 3 of the encoder (`features[5]`, 6 blocks) or stage 3 plus the stage 2 to 3 patch merge (`features[4:6]`) trainable, stages 1 and 2 frozen, a linear 384-to-15 head, AdamW, fp16 autocast with gradient scaling, train mode, 224 px inputs held in memory (decode and padding excluded). Steps 6 to 50 averaged.

| Trainable | Parameters | Batch | Seconds per step | Images per second | Peak GPU memory |
|---|---|---|---|---|---|
| `features[5]` | 10.66 M | 8 | 0.157 | 51 | 0.43 GiB |
| `features[4:6]` | 10.96 M | 8 | 0.133 | 60 | 0.44 GiB |

Batch 8 ran without a memory error, so the fall back to 4 or 2 was not needed. Memory is not the constraint at this depth; unfreezing stage 2 or all stages was not timed. The earlier projection in `PHASE_F_PLAN.md` (30 images per second, 15 min per epoch) was too pessimistic for last-stage fine-tuning. Real training also needs decode and padding on the CPU (about 0.02 s per crop per process), so a throughput of about 45 images per second is used below.

## Projected cost of the declared runs (see `PROTOCOL_F.md`)

Projections, not measurements beyond the numbers above.

**F2 augmentation** (2 augmented views for training, 3 new evaluation views, 1 existing):
- New library passes: 2 training views and defocus and motion evaluation views = 4 passes, 3.0 h (optimistic) to 8 h (pessimistic). The clean and noise03 library caches of run 103 are reused.
- New Swin encodes: 5 views (2 training, noise03, defocus, motion) = about 52 min.
- Estimator refits (wide MLP, 3 seeds, 3 outer folds, rows tripled): not timed in this step; run 094 logged no per-fit time. Expected minutes per fit on the GPU, to be measured when step 2 starts.
- Head and Ridge/PCA refits, 5 folds on three times the rows: baseline fits took 43 to 80 s per fold (runs 105 and 106); about 3 to 4 min per fold, 20 min in all, for LIB-R4 v2 and the same order for the image-only twin.
- Total: about 5 to 10 h wall, spread over about 3 working days with idle GPU time.

**F1 fine-tuning** (declared: `features[4:6]`, 3 epochs, 3 outer folds, 2 backbones per fold):
- 6 fits of about 18,000 crops x 3 epochs at about 45 images per second: about 20 min each, 2.0 h.
- Feature recomputation with each fitted backbone for all 27,385 crops, 4 views (clean, noise03, defocus, motion) x 2 backbones x 10 min: about 1.4 h.
- Library passes are backbone independent and are shared with F2 (the evaluation views).
- Estimator, head and twin refits: as for F2, about 40 min.
- Total: about 4 to 5 h wall beyond what F2 already produced.

Both fit well inside the window to 27 December 2026 (three weeks). The binding constraint is the library on augmented views, not the GPU.

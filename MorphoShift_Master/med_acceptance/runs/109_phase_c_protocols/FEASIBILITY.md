# FEASIBILITY: compute estimates for Phase C on this machine (RTX 4050 6 GB, 12 threads)

Date: 6 December 2026. Estimates only; nothing was timed afresh in this step (no model was run).

## Timing evidence from earlier runs

| Source | Observation | Per crop |
|---|---|---|
| Run 100 log (`100_whoi_crosssite/run_log.txt`): 8,668 small IFCB crops, GPU batch 8, Swin-T plus 16 estimators plus 7 direct measurements | front end 512 crops in about 17 s (16 chunks, 12:09:16 to 12:14:29) | **0.033 s** |
| Run 100, library (23 columns, `libworker`, Pool of WORKERS) | last 14 of 34 chunks in about 300 s (12:14:29 to 12:19:30) | **0.084 s** |
| Run 100 whole run | 672 s for 8,668 crops (front end and library overlap) | **0.078 s** end to end |
| Task brief, run 103 panel (Med crops, 4 workers) | library 0.68 s per crop clean | 0.68 s (larger Med crops) |

IFCB WHOI crops and ZooLake crops (128 px class, DSPC) are small, so run 100's **0.08 to 0.12 s per crop** is the central estimate; **0.7 s** is the pessimistic bound if crops resemble the Med crops. The image-only comparator needs only the Swin features, which the front end already produces (about 0.03 s per crop), so it costs nothing extra.

Not measured and flagged: EBM fit time with many classes. The EBM fits one additive model per class, so time grows about linearly in classes and in rows. LIB-R4 v2 fitted 27,385 rows by 15 classes; a 80-class, 80,000-row WHOI fit is roughly 5 times the rows and 5 times the classes, about 25 times the Med cost, before interactions. Run 108's fit duration is not in its log, so a pilot fit is needed (not done here: no model fitting in this step). Plan on **hours, not minutes**, and use `outer_bags` as in run 105 only if the pilot allows.

## Dataset sizes under caps (from `cap_sizes.py`)

Training pool 2006 to 2013 (all-years zip): 458,635 images, 81 classes (80 with at least 30 images, 75 with at least 100).

| Per-class cap | Training images | Classes at the cap |
|---|---:|---:|
| 500 | 31,125 | 47 |
| 1,000 | 50,169 | 33 |
| 2,000 | 80,095 | 26 |
| 3,000 | 102,530 | 19 |
| 5,000 | 136,386 | 14 |
| 10,000 | 190,615 | 10 |
| none | 458,635 | 0 |

2014 test (2014 zip): 27,330 images excluding `mix` and `detritus` in 92 classes (21,196 with a 2,000-per-class cap); `mix` 266,156 and `detritus` 36,346 on top.

## Estimates by benchmark (front end plus library, one pass over each crop)

| Benchmark | Crops to process | At 0.1 s | At 0.7 s | Remarks |
|---|---:|---:|---:|---|
| **WHOI 2014, cap 1,000** (train 50,169 + test 27,330) | 77,499 | 2.2 h | 15 h | smallest sensible training set |
| **WHOI 2014, cap 2,000** (80,095 + 27,330) | 107,425 | 3.0 h | 21 h | recommended primary |
| WHOI 2014, cap 5,000 (136,386 + 27,330) | 163,716 | 4.5 h | 32 h | sensitivity |
| WHOI 2014, no cap (458,635 + 27,330) | 485,965 | 13.5 h | 94 h | not recommended |
| `mix` test (full 266,156) | 266,156 | 7.4 h | 52 h | do not score in full; a day-stratified sample of 3,000 `mix` plus 3,000 `detritus` costs 0.2 h at 0.1 s |
| **WHOI22 approximate** (6,600 images, exact set if supplements obtained) | 6,600 | 0.2 h | 1.3 h | trivial; an 80-class WHOI base for context is not needed |
| **ZooLake** (17,943) | 17,943 | 0.5 h | 3.5 h | Swin features on 3 channel upsampled crops; library on DSPC crops |
| **ZooLake2** ID test (15% of 29,499 = about 4,425) plus 10 OOD cells (about 10,000) | about 15,000 | 0.4 h | 2.9 h | OOD cells capped at 1,000 |

Wall-clock budget: Phase C is 3 weeks in the roadmap. Under the central estimate everything except the uncapped WHOI training fits in about 10 GPU/CPU hours in total, plus EBM fits (unmeasured). Under the pessimistic bound the capped WHOI 2014 run alone needs about 21 h; run it in chunks as run 100 did (resumable chunks) and in the background.

## Effect of caps on comparability

- The published RF and CNN trained on a **random 20% of all pre-2014 ROIs (about 650,000), uncapped**, so class priors followed nature. A per-class cap changes training priors toward flatter classes, which helps rare classes and hurts the prior-dominated classes. It is a deliberate deviation. The mean daily unweighted F1 rewards rare-class recall, so a cap is likely to help; it must be declared and the image-only comparator gets the same cap, so the comparison between the two models stays fair. The comparison with the published 0.27 and 0.42 does not stay exact.
- Because the local training pool (458,635, no `mix`) is smaller than the paper's 650,000 draw, even the uncapped local run would not be the published protocol.
- For ZooLake and WHOI22 no cap is needed (small sets).
- Test sets are not capped except `mix` and `detritus` (see protocol), so the test distribution stays the real 2014 one.

## Disk and memory

- Zips are read in place; crops are decoded one at a time (as run 100). Feature caches: Swin-T 768-d float32 for 108,000 crops is about 0.33 GB; the 50-column input matrix is small.
- GPU 6 GB: Swin-T inference at batch 8 is safe (run 100). Do not share the GPU with another long job.

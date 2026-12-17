# Run 103: measurement-set repair (amendment, 5 December 2026, written about 20:15 IST)

Written before any number in this run was computed. Plan: `research/ROADMAP_2026-12-04.md`, Phase B, workstream W1.
Brief: `.claude/handoffs/20261205-1000-phase-b-measurement-repair.md`.

## Status and data
- Exploratory model development on the **27,385 run 094 training crops (42 days) only**.
- No development crop is scored. The Med reserved test, the DAPlankton FlowCam reserve and SYKE 2022 are not read.
- Frozen LIB-R4 (run 096) and all hash-locked files are unchanged. New code lives only in this folder.
- Inputs: run 094 cross-fitted estimates (`assess`), step3 `library.npz` (the 23 columns of the frozen bundle), run 008 features.

## Harness
A copy of run 101 `stage_budget`, config k4: `GroupKFold(5)` over the 42 days; per fold, library NaNs filled with
fitting-fold medians, Ridge(alpha=1) on (estimates + library) -> image features, PCA(4) of the residual (random_state 42),
head `pilots.ebm` (run 044 settings, 3 interactions, inverse class-frequency weights) trained on recorded values + library
+ PCs and assessed on estimates + library + PCs. New columns are appended to the library block and so also enter the Ridge.
**Gate:** with no new columns the CV macro-F1 must be 91.44 +/- 0.02, otherwise the run stops.

## Candidate families (all measured with `library_v3.py`; NaN where undefined)
- **F1 setae** (8): terminal branches of the skeleton of the segmentation mask, after pruning spurs shorter than
  max(4 px, 0.03 x major axis). `set_end_count`, `set_thin_count` (terminal branches whose mean width is below half the
  median skeleton width), `set_len_mean_rel`, `set_len_max_rel`, `set_len_total_rel`, `set_angle_mean`, `set_angle_std`
  (angle between branch chord and principal axis, degrees), `set_straightness` (chord / path length).
- **F2 chain profile** (7): width profile (2 x distance transform of the mask, holes and pale gaps kept) sampled along the
  longest geodesic path of the skeleton of the closed envelope. `mp_len_rel`, `mp_cell_count` (segments between width
  minima), `mp_cell_aspect` (median segment length / median width), `mp_gap_frac` (share of samples below 0.3 x the 90th
  percentile width), `mp_acf_peak`, `mp_period_over_width`, `mp_end_mid_ratio` (mean width of the outer 15% ends /
  middle 30%).
- **F3 texture and moments** (8): `tex_con_d1`, `tex_con_d4`, `tex_cor_d1`, `tex_cor_d4` (grey-level co-occurrence
  contrast and correlation, 16 levels, inside the envelope, averaged over 4 angles), `tex_ring_low`, `tex_ring_mid`
  (share of non-DC Fourier power at 1-4 and 5-12 cycles per crop), `mom_hu1_log`, `mom_hu2_log` (Hu moments of the envelope).
- **F4 noise-robust segmentation** (net 0 columns): the grey image is Gaussian-smoothed (sigma 1.0 px), the frozen
  `make_mask` is applied, each contour (outer and hole) is low-pass filtered with Fourier descriptors (at most 64 harmonics,
  a quarter of the contour length if that is smaller), the mask is redrawn, and the **frozen `measure`** is run on it. The 23
  re-measured columns (`rob_*`) **replace** the 23 originals. Interpretation of the brief: "re-measuring the existing 23
  columns" cannot fit the 4-8 column cap as additions, and appending noisy originals beside robust copies could not repair
  noise behaviour; replacement keeps the column count and each column's physical meaning.
- Skeletonema is not one of the 15 Med classes, so no Skeletonema F1 exists here.

## Configurations
`base`; `F1`, `F2`, `F3`, `F4` (each alone on the baseline); `all`; `all_minus_F1`, `all_minus_F2`, `all_minus_F3`,
`all_minus_F4`; and `v2` (the selected set below) if it is not already one of these.

## Noise check
The v1 library and `library_v3` are recomputed on noise03 copies of all training crops (run 044 recipe: Gaussian
sd 0.03 on [0,1] grey, seed from sha256 of `<ROI>:pilot044:noise03`). Each fold's head, fitted on clean values, is scored on
its held-out days with the noise03 library values (fills from clean fitting-fold medians; residual PCs recomputed through
the fold's Ridge/PCA with the noisy library). Swin features and the 16 estimates stay clean: this isolates the measurement
channel. Full-pipeline noise is only assessed on development, in step 7, if reached.
**Drop** = clean CV macro-F1 minus noise03 CV macro-F1. A family "helps under noise" if its drop (alone on the baseline) is
smaller than the baseline's drop.

## Decision rules (declared now)
1. **Family selection.** A family passes if, alone on the baseline, either
   (a) clean gain >= +0.3 macro-F1 with at least 4 of 5 folds positive, or
   (b) its noise03 drop is at least 0.3 smaller than the baseline's and its clean gain is >= -0.1.
2. **LIB-R4 v2** = baseline plus (for F4: replaced by) the passing families.
3. **W1 kill rule.** v2 passes only if its clean CV macro-F1 gain over the reproduced baseline is >= +1.0 **and** its noise03
   drop is <= the baseline's drop. Only the selected set is judged; the other configurations are descriptive.
4. Every gain is reported with a day-clustered bootstrap interval (2,000 draws, seed 42, 42 days; run 042 `interval`).
   Selection uses the same folds that report it, so a pass carries mild selection optimism; this is stated in the report.
5. **Outcomes.** Pass: freeze LIB-R4 v2 in a dated amendment (run 105) and score development once, non-confirmatory.
   Fail: report W1 as negative and keep LIB-R4.

## Also reported
Accuracy, mean residual share, per-class F1 for both Chaetoceros classes, Leptocylindrus and the chain formers
(Asterionellopsis, Chaetoceros x2, Hemiaulus, Leptocylindrus, Tenuicylindrus, Thalassionema, Thalassiosira gravida),
NaN rate per new column, seconds per crop.

## Outputs
`library_v3.py`, `run.py`, `metrics.json`, `REPORT.md`, `run_log.txt`, `work/`.

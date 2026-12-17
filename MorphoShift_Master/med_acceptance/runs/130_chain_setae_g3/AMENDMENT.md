# Run 130: chain and setae measurements (G3 of run 129; amendment, 12 December 2026)

This amendment was written and committed before any new measurement was computed and before any number in this run was seen. Every result is reported, whatever it shows.

## Why

Run 129 M found that none of v3's four residual components can be named. All are unnamed, with cross-validated R² of 0.14 to 0.40 from 292 named columns. The gallery of the largest one (residual_2, 2.05% of the term importance) shows a visual axis:
- at one end, regular chains of box-shaped cells with fine setae (*Chaetoceros* spp.; *C. curvisetus* also scores high);
- at the other, zigzag or star colonies of dark triangular cells (*Asterionellopsis*).

The current library misses this for three reasons:
1. Its chain profile runs along the straight principal axis (step-3 `library.py`, `chain_*`), so curved chains blur.
2. Its tortuosity (`skel_tortuosity`) cannot tell an arc from a zigzag.
3. Setae are thin, faint lines that the hysteresis mask largely drops. The `prot_*` columns, pruned in run 121, only see thin parts already inside the mask.

**Label.** These measurements were chosen after seeing the residual map, which itself came after every earlier result. Every model in this run is **selected after seeing results** and is scored on the reused pool. The sealed-test headline (87.45) is not touched.

## The measurements (fixed code; no learned component)

New module `130_chain_setae_g3/chain_setae.py`, one function `measure(gray) -> 12 values`. It is deterministic and has no fitted parameter. It uses the step-3 `library.make_mask` (imported read-only) for `kept`, and the same `solid` construction as step-3 `library.measure` (closing, then hole filling). `major` is the major-axis length of `solid`. `c0 = |g − median(border)|` on the unsmoothed gray image scaled to 0..1.

**Medial-path profile (4 values).**
- **The path:** the longest geodesic path through the skeleton of `solid` (the a→b path of step-3 `_graph_len`, recovered from Dijkstra predecessors), smoothed with a 5-pixel moving average and resampled at 1-pixel steps.
- `mp_iprof_acf_peak` and `mp_iprof_period_rel`: `c0`, averaged across the local width (±half the 2×EDT width at each path point, along the normal), detrended as in step-3 (`uniform_filter1d` over max(5, n/3)). Then the step-3 `_acf_peak`. The period is divided by the path length.
- `mp_wprof_acf_peak`: the same, on the width profile (2×EDT along the path).
- `mp_cells_est`: path length / period, or 0 when there is no ACF peak.

**Path curvature (3 values).** Turning angles Δθ between successive 4-pixel chords of the smoothed path.
- `curv_total_abs`: Σ|Δθ| / π.
- `curv_sign_consistency`: |ΣΔθ| / Σ|Δθ|. It is 1 for a constant arc or helix, near 0 for a zigzag, and 0 if Σ|Δθ| = 0.
- `curv_radius_rel`: the radius of an algebraic (Kåsa) circle fit to the path points, divided by the path length, capped at 10. It is 10 for paths shorter than 12 pixels.

**Setae (5 values).**
- `R = skimage.filters.sato(c0, sigmas=(1, 1.5, 2), black_ridges=False)`.
- The body zone is `solid` dilated by max(2, round(0.02·major)) pixels.
- Threshold `t = median(R_out) + 6 × 1.4826 × MAD(R_out)`, where `R_out` is R outside the body zone.
- Candidate pixels are those outside the body zone with R > t. They are skeletonised; components shorter than 8 skeleton pixels are dropped.
- A component is kept as a seta if its nearest pixel lies within 0.1·major of the body zone.

From the kept components:
- `setae_len_rel`: total skeleton length / major.
- `setae_n`: number of kept components.
- `setae_mean_len_rel`: mean component length / major.
- `setae_straightness`: mean end-to-end distance / geodesic length, over components of at least 15 pixels (NaN if there are none).
- `setae_angle_to_axis`: mean |sin| of the angle between each component's principal direction and the body's major axis (NaN if no component).

**Undefined cases.** With no mask, every value is NaN. Otherwise, lengths and counts are 0 and the ACF values are 0 as in step-3. Remaining NaNs are filled with training-fold medians, as the library columns are.

**Views.** Clean crops for all 36,983 pool crops. noise03 views (`morphoshift.measure.noise03`) for the 27,385 training crops, needed only for A11's rule 5. Images are read through `data.ImageStore`; no reserved ROI is decoded.

## Gate before any model fit (visual, label-blind to scores)

A panel PNG of 30 crops: the first 10 by ROI order of each of *Chaetoceros* spp., *C. curvisetus* and *Asterionellopsis*. Each shows the medial path and the kept setae overlaid. It is checked by eye before any fit:
- If the setae overlay clearly misses visible setae, or marks non-setae, on more than 10 of the 30 crops, the setae family is dropped. The run continues with the 7 path values, and this is logged.
- If the medial path does not follow the chain on more than 10 of 30, the path and curvature families are dropped likewise.

A run-time check is also made: the median measurement time per crop is logged.

## Models (run 121 seed-42 folds; seed 44 only where a rule below says so)

**G3, end to end.** Run 129's G2 (measured concept inputs, no residual, A4 EBM, A5 offsets, optional A10 layer) with the 12 new columns appended to the library block.
- The new columns get a new group `chain_setae`. It is not in run 105's allowed pair list, so they enter as main effects only, with no monotonicity constraint.
- No Swin-T output enters any step.
- This is a measurement only; nothing is adopted.

**A11, v3 plus the new columns.** v3 (A0+A4+A6+A5, residual k=4) with the 12 columns appended to the library block on the same terms. The residual Ridge then also regresses on them.
- This is an **adoption arm under run 121 AMENDMENT §5**, judged against A8 (v3):
  1. seed-42 gain ≥ +0.30;
  2. seed-44 gain > 0;
  3. lower bound > −0.25;
  4. fixes > breaks;
  5. noise03 drop rise ≤ 0.50;
  6. residual share ≤ 10%.
- The Addendum J futility stop applies: seed 44 runs only if seed 42 passes rules 1, 3, 4, 5 and 6.
- If adopted, the configuration becomes v3.3 under the label "selected after seeing results". It needs its own freeze run, and the paper headline stays 87.45.

## Reported

**G3 against G2** (seed 42, paired day-block bootstrap, 2,000 draws, seed 42):
- the gain;
- per-class F1, with *C. curvisetus*, *Chaetoceros* spp. and *Asterionellopsis* named;
- the share of the residual's contribution recovered: (G3 − G2) / (v3 − G2), reported only if v3 − G2 > 0.

**G3+layer against v3.2, and G3 against v3.**

**The end-to-end reading rule, fixed now.** The paper may describe G3 as a practical end-to-end glass box only if the lower 95% bound of (G3+layer − v3.2) is above −1.0 macro-F1. Otherwise G3's cost is reported as the price of removing Swin-T.

**A11:** the six rules, scores, per-class F1, the residual share, and the decision.

**The measurements:** each one's distribution by class (median, IQR), and its Spearman ρ with run 129's four residual components. This tells how much of each component the new measurements name.

## Order and limits

- Starts after run 129 cost ends.
- Order: measurement code and panel, then the gate, then clean measurements, then noise03 measurements, then G3 (20 fits), then A11 seed 42 (20 fits), then A11 seed 44 if allowed.
- At most two EBM processes; measurement workers at most 4.
- If the run must stop, finished parts are reported and missing ones named.
- Pool reused; one split seed for G3. No multiplicity correction. No reserved crop is read.

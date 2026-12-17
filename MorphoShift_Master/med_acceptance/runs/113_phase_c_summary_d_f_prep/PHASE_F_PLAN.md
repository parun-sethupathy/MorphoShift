# PHASE_F_PLAN: optimisation phase (fine-tuning, augmentation, synthetic images): plan, not started

Draft of 6 December 2026. Nothing here was run, fitted or scored. Roadmap basis: section 4 (phase F, "after C"), "Decisions added 5 December 2026" item 3. Cost figures are **projections from earlier timings** on this machine (RTX 4050 laptop GPU with 6 GiB, 12 threads), marked as such; a 10-minute pilot would replace each before any amendment.

## 1. What phase F can and cannot buy (from earlier results)

- The home gap is 87.45 (LIB-R4, Med reserve) against 94.05 for image-only. Run 094 attributed it mostly to **missing information in the named inputs** (3.5 points), head capacity borderline (1.8 to 2.7), **estimation error not material**. Run 096 and 101: giving the head the true measured values (C+) adds only +2.05. So a better Swin estimator can recover about two points at most.
- Run 103 (measurement repair) reached +0.72 on the 42 training days (kill threshold +1.0); run 104/107 (head) +0.2 to +0.7; run 105/106 (glass-box items) +0.09. Run 083 screened larger backbones: Swin-Base +0.81 clean, PVT v2-B5 +1.03 under noise, intervals including zero, with concept error rising.
- Phase C showed the loss against image-only grows under shift (12 to 17 points on ZooLake2). Whatever phase F does to the image-only head also helps the comparator, so **the gap to image-only can widen even when the glass-box model improves**. Phase F is therefore a test of whether the glass-box model improves in absolute terms and holds its ratio to a fairly tuned image-only head, not a route to winning.

## 2. Options

| Option | What changes | Rough cost (projection) | Fairness twin | Main risk |
|---|---|---|---|---|
| F1 backbone fine-tuning | Fine-tune Swin-T (last stages or all) on Med training days, then refit the 16 estimators on the new features | Frozen forward is about 80 to 106 images/s on this GPU. Training is roughly 3 times slower (about 30 images/s, batch 8 with accumulation), so about 15 min per epoch over 27,385 crops; 10 epochs about 2.5 h per fit; a 5-fold day-grouped CV about 12 h, plus feature and library recomputation (0.078 s/crop end to end, 36 min per pass). Memory failures at batch 8 are likely, fall back to 4 or 2 as the earlier campaign did | Fine-tune the same backbone with a linear image head, same epochs and folds | Estimators refitted on a changed backbone invalidate run 044 and every frozen hash; image-only gains more than the glass-box (section 1) |
| F2 augmentation | Blur, noise, rotation, brightness views of training crops for the estimators and heads; library recomputed on each view | One extra view costs about 36 min (27,385 x 0.078 s); run 044 already has 5,000 matched noise views, run 098 stress panels exist. Head refits take minutes (EBM fit about 1 to 2 min per 3,000 rows, more on 27k rows) | Same views for the image-only head | Noise robustness is the known weak spot of the image-only head and blur of the glass-box model; augmentation could shift the trade-off rather than lift both |
| F3 synthetic images | Train a conditional GAN or small diffusion model on Med crops, add generated crops of rare classes | Days of GPU time on 6 GiB (no earlier timing; unknown); generated crops need a morphology check by eye | Same generated images for image-only | Invented morphology (fake setae, wrong chains) would corrupt exactly the measurements the library reads; a gain would be hard to attribute; weakest evidence base. **Not recommended as a first step** |

Declared for any option: synthetic images are training only and declared in a dated amendment; no generated image is ever scored.

## 3. Fairness rule

The image-only comparator receives the same tuning in the same protocol (same folds, epochs, views, synthetic images, selection rule and number of configurations tried). The report lists the number of configurations tried per model. The same estimates-only inputs are used when the model is compared on the Phase C sets.

## 4. Measuring a gain without touching a reserve

1. **Development:** day-grouped cross-validation on the 42 training days (27,385 crops), 5 folds, exactly as runs 105 and 106 (the baseline LIB-R4 v2 reproduces 91.52; LIB-R4 91.44; noise03 drop 1.46). One configuration per option declared before the first fold is scored; no search on these folds beyond that. Run 107 shows the cost of searching: inner-fold gains averaged +0.97 and shrank to +0.22 on outer folds.
2. **Adoption rule:** the one of runs 105 and 106: within or above baseline macro-F1 with a day-clustered paired interval, noise03 drop no worse than baseline, readability no worse (terms, share of residual). A gain of at least +1.0 macro-F1 with the lower interval bound above 0 on the 42 days is the switch threshold used in W1 and W4.
3. **Held-out confirmation, never the spent Med reserve:** (i) fresh Med days if any exist (open item: an audit of which Med station-days were never used for fitting, development or the reserve), (ii) **SYKE 2022 once**, (iii) with a roadmap amendment, the Phase C sets as secondary non-selection confirmations (WHOI 2014, ZooLake, WHOI22): they were scored for LIB-R4 v2 only, never used for choosing anything, so scoring a frozen phase F model on them later creates no selection effect, provided the model is frozen before the first look. They do not count as the roadmap's "new held-out data" until that amendment is made.
4. **Reporting:** macro-F1, accuracy, balanced accuracy, ECE, Bray-Curtis, noise and blur stress, the share of the glass-box part, for the phase F model, LIB-R4 v2, the tuned image-only head and the untuned one.

## 5. Ordering of D and F

Phase D scores LIB-R4 v2 once on SYKE 2022. After that, SYKE 2022 is not clean held-out data for a phase F model chosen afterwards.

| Option | What happens | Trade-off |
|---|---|---|
| (a) Run D now on frozen v2 | SYKE 2022 and the DAPlankton FlowCam reserve are used for v2 only | Fast. Phase F gains must then be confirmed on fresh Med days (not known to exist) or on the Phase C sets (needs the roadmap amendment). v2 is likely not the final model, so the one-shot is spent on a model that may be superseded |
| (b) Fix the F protocol first, then run D on v2 and the F model in one shot | Phase F is developed on the 42 days; the F model and its image-only twin are frozen and scored together with v2 in a single SYKE 2022 pass | Keeps SYKE 2022 clean for F and costs only calendar time (development about 1 to 2 weeks per option from the cost table). Risk: D waits; F may be moot (section 1) |
| (c) Run F first, use SYKE 2022 only once at the end | Same as (b) but D on v2 alone is never run | Cleanest, but D (repair confirmation of v2) is dropped; the roadmap listed D before the paper draft (phase E) |

**Recommendation: (b), with a time box.** Declare the F protocol now (one configuration per option, adoption rule, twins, section 4) and set a fixed development window (for example 3 weeks of wall time, fewer if F1 is skipped). At the end of the window, whatever exists is frozen (including "no F model"), and SYKE 2022 is scored once with v2, LIB-R4, the image-only head and the F model and its twin if it exists. This costs nothing if F fails and keeps the only clean confirmation set intact if it succeeds. The DAPlankton FlowCam reserve follows the same rule independently of SYKE.

Suggested order inside F, cheapest and most informative first: F2 augmentation (cheap, tests the noise/blur trade-off), then F1 on the last stages only, F3 last or never.

## 6. Open items

1. Audit of unused fresh Med days (list at the metadata level, no image decoding).
2. Pilot timing of a Swin-T fine-tune step on this GPU (training images only).
3. Whether the user accepts the Phase C sets as secondary confirmations (roadmap amendment).
4. The time box and which options to include.

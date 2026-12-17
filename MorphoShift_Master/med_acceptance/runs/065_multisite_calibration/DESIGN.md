# Equal-budget multi-site calibration

Test whether a head trained on both Med and earlier WHOI crops recovers later WHOI performance while retaining performance on SMHI and Red Sea. These three score cohorts have already been inspected and are suitable for diagnostics. Use the frozen 23-concept extractor and a separate image-only reference. Do not change labels, encoders or score cohorts.

Fit 100 labeled images per group per seed, allocating all 100 to Med, all 100 to WHOI, or 50 to each. Match the five seeds, solver, weighting and scaling. Choose Med ROIs in station-day rounds, WHOI ROIs from the existing chronological draw, and nest the mixed samples within the single-site draws. Fit on Med source-training rows and early WHOI only. The reported vote aggregates five fits. Report individual seed scores separately.

Compare the mixed concept head with the WHOI-only head on later WHOI and the Med-only head on both external cohorts. A practical signal requires no point estimate loss larger than one macro-F1 point versus these three comparators, and at least a two-point gain on one cohort with a paired acquisition-day interval above zero. This diagnostic cannot qualify deployment or unseen-taxon rejection.

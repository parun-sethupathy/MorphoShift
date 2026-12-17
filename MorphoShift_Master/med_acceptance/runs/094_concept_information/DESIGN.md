# Run 094 · Where does the concept model lose accuracy?

Status: **design, awaiting approval.** Drafted 2 December 2026. Implements master context §7.2, step 2. Nothing has been fitted yet.

## Question

The frozen concept model (run 044) scores 88.19% development macro-F1, while the matched image-only model scores 96.16%. This run asks which of three things causes most of that gap:

1. **Missing information.** The 23 named measurements don't carry enough class information, even when exact.
2. **Estimation error.** The measurements carry enough information, but the image-based estimates of the 16 learned measurements are too inaccurate.
3. **Head capacity.** The interpretable class head (the EBM, which allows only three pairwise interactions) can't use all of the information the inputs carry.

Each answer points to a different next step. Missing information means repairing or expanding the measurement set. Estimation error means adapting the encoder (step 4). Head capacity means redesigning the class head. Fine-tuning the encoder only helps in the second case.

### What earlier evidence predicts

On the 7,790-crop source cohort, run 091 fed all 23 recorded or clear-image values into the frozen head and scored 85.16%. That is *below* the 86.50% the same head scored on its own estimates, and 7.66 points below image-only. This hints that missing information or head capacity matters more than estimation error. However, that head was fitted once on recorded values and then evaluated on a cohort that had been inspected many times, so it does not separate the causes. This run separates them on fresh grouped folds.

## Data (training role only)

- **Cohort:** the 27,385 training crops over 42 station-days, taken from the immutable 007 split (SHA-256 `cee2fa30…0161`).
- **Development crops:** not used for any fitting, selection or scoring here. They stay available for the later candidate comparison.
- **Reserved crops:** never touched. They aren't even in the feature cache this run uses.
- **Image features:** the frozen Swin-Tiny pooled 384 features plus log width and height (386 inputs), from `008_image_pilot/features.npy`. They are loaded and hash-checked through the existing `025_full_direct/scale.py::load_inputs`.
- **Recorded measurements:** the 16 published IFCB V2/V4 values (the same `y[:, :16]` the projections are trained on), plus the seven direct pixel values:
  - the three grid values (from `y[:, 16:]`);
  - the four contrast reflection values (`026_concept_capacity/symmetry_cues.npz`).

  The order is the frozen 23-input schema.
- **No new image reads.** The direct pixel values are computed straight from each crop and are identical in every arm, so estimation error only affects the 16 learned measurements.

## Folds (already dry-run)

| | Outer assessment folds | Inner cross-fitting folds |
|---|---|---|
| **Method** | `StratifiedGroupKFold(3, shuffle=True, random_state=42)` on `day_group` | `StratifiedGroupKFold(3, shuffle=True, random_state=43)` inside each outer fitting portion |
| **Result** | Fitting portions: 17,441 / 19,782 / 17,547 crops. Assessment portions: 9,944 / 7,603 / 9,838 crops over 11 / 18 / 13 days. All 15 classes in every portion; smallest class in an assessment fold has 84 crops | All 15 classes in every inner fitting portion |

Every training crop is assessed exactly once. All scores below are computed on the pooled out-of-fold predictions.

## Measurement estimates (the cross-fitted "E" values)

- **Same recipe as run 044:** a wide regressor (386 → 256 → 128 → 16, GELU), AdamW with learning rate 1e-3 and weight decay 1e-4, Huber loss, and target median/IQR scaling taken from that fit's own training rows. It trains for 40 epochs, with seeds 42/43/44 averaged and outputs clipped to the fitting range.
- **Assessment crops:** estimated by regressors fitted on the whole outer fitting portion.
- **Fitting crops:** estimated out-of-fold by regressors from the inner folds, so the class head trains on realistic, imperfect estimates rather than on values the regressor has already seen.
- **Fit count:** 3 outer folds × (3 inner + 1 full) × 3 seeds = 36 small fits on cached features.
- **No noise augmentation.** This run diagnoses clean crops only. Noise robustness is a separate question that later candidates must still pass.

## Arms

Every arm uses inverse class-frequency sample weights, as in run 044.

| Code | Class-head inputs (fit → assess) | What it measures |
|---|---|---|
| **R** | Recorded 23 → recorded 23 | Information available in exact measurements |
| **E** | Cross-fitted estimates 23 → estimates 23 | The realistic concept model, retrained to match its inputs |
| **R→E** | Recorded 23 → estimates 23 | The run 044 policy. Reference only; step 3 studies it properly |
| **I** | 386 image features → same | Image-only reference |

Each input set is fitted with three head families:

| Head | Role | Settings |
|---|---|---|
| **Sparse logistic** | Simple, interpretable | L1 penalty, SAGA solver, standardized inputs; C ∈ {0.1, 1, 10} chosen by inner grouped folds on macro-F1 |
| **EBM** | The current head | Parameters cloned from the reference EBM used by run 044 (`022_additive_tuning/selected_ebm.joblib`), with 3 pairwise interactions. A 0-interaction variant is also fitted on R and E only |
| **Flexible** | Diagnostic upper reference, not a candidate model | `HistGradientBoostingClassifier` with fixed settings: learning rate 0.05, 500 iterations, early stopping on a grouped inner fold, seed 42 |

Arm I uses the sparse logistic and flexible heads only, because an EBM on 386 features is impractical.

## How the gap is split

Everything is computed on the same pooled out-of-fold predictions:

- **Information gap** = flexible on I − flexible on R
- **Estimation gap** = R − E, per head family
- **Capacity gap** = flexible − EBM on the same inputs (R and E separately)
- **Policy preview** = E − R→E with the EBM. This matters because run 044 is a recorded-trained head.

The three gaps overlap and are not exactly additive. All of them are reported side by side.

## Measurement-level outputs

- For each of the 16 estimated measurements: mean absolute error divided by the fitting interquartile range, R², and Spearman correlation, overall and per class.
- Each measurement's per-class error.
- Permutation importance of each recorded measurement in the flexible R model, computed on assessment folds with 5 repeats. This shows which measurements carry the information and where estimation error is concentrated on measurements that matter.

## Uncertainty

- For every gap: a paired station-day bootstrap over the 42 days, with 2,000 draws and seed 42. Days are resampled together for both arms, in the same way the frozen evaluation contract does it.
- Per-fold values are reported alongside the pooled estimate.
- Regressor seed variation is reported per measurement.
- If any decision gap lands within ±1 point of its threshold, the outer split is repeated with seed 44 before a decision. That repeat is declared now rather than chosen after seeing results.

## Decision rules (fixed before fitting)

A gap counts as **material** when its point estimate is at least 2.0 macro-F1 points and its paired 95% lower bound is above 0.

| Outcome | Next work |
|---|---|
| Estimation gap material, information gap not | Step 4: bounded encoder adaptation (selective fine-tuning or one adapter) |
| Information gap material | Measurement-set repair first, e.g. candidate additional published V2/V4 features or a count concept, under a new design. Encoder adaptation alone can't close this gap |
| Capacity gap material on R | Class-head redesign: more interactions, other interpretable heads, with step 3's input-policy comparison |
| Policy preview material | Step 3's estimate-trained head becomes the leading change |
| Nothing material | The remaining gap is spread out; report it and proceed to step 3 as planned |

Several outcomes can be true at once. If so, all of them are reported, and the planned steps are ordered by gap size.

## Compute and timing

- Regressors: 36 fits on about 12,000–20,000 rows × 386 features.
- Gradient boosting and logistic heads: fast on the CPU.
- EBMs: 12 fits in total (R and E, with 3 and 0 interactions, in each of 3 folds), which is the dominant cost. The R→E arm reuses the R heads and needs no new fits. A pilot fit on one outer fold is timed first. If the projected total exceeds 4 hours, the 0-interaction EBM variant is dropped first.
- Expected total: a few hours, all on cached features, using about 2 GB of GPU memory at most.

## Safeguards and outputs

- **Before fitting:**
  - recheck the split, feature cache and source hashes (as in run 093);
  - assert that no development or reserved ROI enters any matrix;
  - assert that every crop is assessed exactly once.
- **Outputs:**
  - `config.json`: hashes, fold assignment, settings, `development_scored: false`, `reserved_test_evaluated: false`.
  - `estimates.npz`: cross-fitted estimates for all 27,385 crops, for reuse in step 3.
  - `predictions.csv`: per-crop, per-arm predictions.
  - `metrics.json`
  - `REPORT.md`
- **Reruns** must reproduce `predictions.csv` exactly.

## Known limits

- **Clean crops only.** Blur and noise effects on estimation are not covered.
- **The flexible head is a reference ceiling for this input family, not a mathematical bound.**
- **The EBM's settings were carried over from an earlier selection** that used development data. This run inherits them and does not re-tune them.
- **Published V2/V4 values are measurement proxies with their own errors.** "Recorded" means published, not biologically true.

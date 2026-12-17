# Run 133: image-level overlap audit of spent external sets (report)

16 December 2026. Pre-registration: `AMENDMENT.md` (commit 9447f46), with erratum 1 (commit 8d612be), which was committed before the valid run.

This run reads images only:
- No model was scored, refitted or re-predicted. No reported score changes.
- No home image and nothing under `097_reserved_test` was opened. Every path passed `lock()`.

Outputs:
- `metrics.json`: the primary rule plus P1 and P2.
- `p2b_chance.json`: P2b.
- `work/pairs_A.csv`: not tracked.

## 0. Run history (read this first)

**First execution, invalid** (kept in `work/first_run_invalid/`; the code is `work/run133_first_run.py`):
- **ZooLake decoding:** 10.33% of ZooLake images failed to decode. The stop rule fired. The cause was one zip handle shared across threads.
- **Matching wrongly chained:** matching ran anyway, because it was chained after the stopped step. That has been fixed: `match()` now refuses to run past the stop rule.
- **Class names:** 4 SEA classes were skipped because of a `_`/`-` naming difference.
- **Nothing from that execution is reported.**

**Second execution, valid.** These are the numbers below.
- **Failed decodes:** 0 in SEA (51,622), 0 in SYKE 2022 (63,074) and 0 in ZooLake (56,964).
- **Class pairing:** all 31 SEA classes found their SYKE class.

## 1. Can the pre-specified rule be trusted? (nulls)

The primary rule calls a pair a near-duplicate when pHash Hamming ≤ 10 AND Swin-T cosine ≥ 0.95.

The null is the share of reference images that pass the rule against a *different* image of their own set:

| Null set | Primary rule | P1: pHash only (post hoc) |
|---|---|---|
| SYKE 2022, within class | 0.74% | 94.84% |
| ZooLake2.0 training, within | 2.21% | 94.46% |

- **Primary rule:** both nulls are below the pre-set 5% limit, so a primary-rule match reads as "the same image". One SYKE class is an exception: Monoraphidium_contortum has a null of 20.2%.
- **P1, pHash only:** the null is about 95%. pHash on these images is dominated by the padded background, so it matches almost any image to some other image. **P1 is uninformative and is not used for any conclusion.**

**Recall on known copies:** the primary rule found every byte-identical pair: 379 of 379 for ZooLake test against ZooLake2.0 test, and 2,183 of 2,183 for ZooLake test against ZooLake2.0 training.

## 2. ZooLake and ZooLake2.0 (primary rule)

| Pair (query → reference) | Queries | Near-duplicates | Byte-identical (MD5) | Near-duplicate, not byte-identical | Expected at null rate (2.21%) |
|---|---|---|---|---|---|
| B1 ZooLake test → ZooLake training | 2,692 | 51 (1.89%) | 0 | 51 | about 59 |
| B2 ZooLake test → ZooLake2.0 test | 2,692 | 414 (15.38%) | 379 | 35 | about 59 |
| B3 ZooLake test → ZooLake2.0 training | 2,692 | 2,199 (81.69%) | 2,183 | 16 | about 59 |
| C ZooLake2.0 test → ZooLake2.0 training | 4,425 | 108 (2.44%) | 0 | 108 | about 98 |
| D OOD → ZooLake2.0 training | 9,522 | 221 (2.32%) | 0 | 221 | about 210 |

**Reading:**
- **B1, C and D (each test set against its own training split, and the OOD set):** near-duplicate rates match the rate at which distinct ZooLake2.0 images pass the rule. The audit finds no excess of near-duplicates between test and training images. The retrained ZooLake and ZooLake2.0 scores carry no near-duplicate inflation that this method can detect.
- **B2:** the two test sets share **379 byte-identical images**. The 35 further matches are within the count expected by chance (about 59), so they are not evidence of further shared images.
- **B3:** **2,183 ZooLake test images are byte-identical to ZooLake2.0 training images**. The 16 further matches are within chance.
- **Correction for the manuscript:** drafts up to AIR v0.5 say the two *tests* share 2,183 images. The tests share 379. The 2,183 are ZooLake test images that occur in ZooLake2.0 *training*. The two retrained results are therefore not independent: ZooLake2.0's model was trained on 2,183 of ZooLake's test images. The fits are separate, so neither score is inflated by its own training data.

## 3. SEA IFCB and SYKE 2022

### Primary rule (pre-specified)

- **Overall:** 444 of 51,622 SEA images matched (0.86%). The null was 0.74%.
- **Within the eight scored SYKE classes:** 0.83%.
- **Wording rule:** by the pre-set rule (section 3.7), this would give the wording "0.9% of SEA images matched".
- **Why this does not show SEA is a different set:** the rule cannot detect resized copies, so this result is not evidence that SEA holds different images. For SEA file k against SYKE file `_k`, the cosine median is 0.81 (p10 0.67), and only 0.64% of these pairs reach cosine 0.95. The Swin-T embedding of the canonical image is not stable under SEA's 256×256 resize and re-encoding. This was learned from the invalid first run and is recorded in erratum 1.

### Post hoc evidence (P2 and P2b; chosen after the invalid run, so treat it as descriptive)

- **Index partners:** 49,099 SEA images (95.1%) have a same-class SYKE image with the same file number.
- **Hash distance to the partner:** median pHash Hamming 2 (p90 8).
- **Partner at the nearest distance:** for **81.85%** of these SEA images, the same-numbered SYKE image sits at the SEA image's nearest-neighbour pHash distance.
- **Chance baseline (P2b):** a randomly chosen same-class SYKE image sits at that distance with probability **0.09%**.

**Reading:** the file-number pairing is far beyond chance. Together with the identical class names and per-class counts (run 117), this supports the statement that SEA IFCB is a resized, re-encoded copy of 31 SYKE 2022 classes, with file k corresponding to SYKE file `_k`.

**Limits:** the evidence is post hoc, and pHash alone has a high null. It supports the existing treatment, which counts SEA and SYKE 2022 as one test and reports no SEA result. It is not a pre-specified confirmation.

## 4. Consequences

### Scores

No score changes.

### Manuscript text (AIR v0.6)

1. **Methods, ZooLake row of the validation table:** replace "the two tests share 2,183 images" with "the two tests share 379 images; 2,183 ZooLake test images are in ZooLake2.0 training".
2. **Discussion:** the sentence "two of which share 2,183 images" gets the same correction.
3. **Results:** the ZooLake sentence becomes "ZooLake2.0 training holds 2,183 of the ZooLake test images, so the two results are not independent". Add: "an image-level audit found no near-duplicates between any test split and its own training split beyond the chance rate".
4. **Methods, SEA:** keep "count the two as one test". Change "holds resized, re-encoded copies" to say that the audit found the same-numbered SYKE 2022 image to be the closest perceptual match for 82% of SEA images (chance 0.1%), and point to Online Resource 1.

### Limits of this audit

- **What a near-duplicate means here:** "near-duplicate" is defined by a 64-bit pHash and an ImageNet Swin-T embedding.
- **Changes the embedding cannot see past:** resizing defeats the embedding. Heavier crops or other edits could do the same.
- **Hidden overlaps:** overlaps hidden by such transformations within ZooLake would not be detected.
- **Instrument-level overlap:** the audit says nothing about same-day or same-instrument overlap. That remains the stated caveat for the class-stratified ZooLake splits.

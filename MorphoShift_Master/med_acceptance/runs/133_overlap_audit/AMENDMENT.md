# Run 133: image-level overlap audit of spent external sets (amendment)

Written 16 December 2026, before any perceptual hash or embedding in this run is computed, and committed before the audit script runs. This is plan item C1 of `manuscripts/AIR_Springer/PLAN_v0.3.md`, requested by the author on 16 December 2026.

## 1. Purpose and boundaries

Run 133 confirms or bounds the image overlaps the paper already discloses, using image content rather than file bytes.

**It does:**
- read images and compare them with one another.

**It does not:**
- score, refit or re-predict any model;
- change any reported macro-F1.

All sets involved are already spent. Their results stay as reported, and this run cannot change them.

**Sealed-data lock.** The run opens no MedPlanktonSet (home) image, nothing under `runs/097_reserved_test`, and no file whose path contains `reserved`. The script asserts this on every input path.

**Inputs (read-only):**
- `external_data/SYKE_2022/phytoplankton_labeled.zip`: SYKE 2022, 63,074 PNG.
- `DAPlankton/DAPlankton/DAPlankton_sea/IFCB/<31 class folders>`: SEA IFCB, 51,622 PNG at 256×256.
- `external_data/ZooLake/data.zip`, `external_data/ZooLake2/ZooLake2.zip` and `external_data/ZooLake2/OOD_data.zip`. Split labels are those of run 111, `runs/111_zoolake/work/members.csv`, read only.

## 2. What was known before this amendment (stated so it is not mistaken for a result of this run)

### 2.1 SYKE 2022 and SEA IFCB

From run 117, `SYKE_MEMBERS.md`:
- No byte-identical files.
- The 31 SEA IFCB class names and per-class counts equal 31 SYKE 2022 classes.

Format check made while designing this run, 16 December 2026:
- **Images opened:** four SEA images and four SYKE images, all of class Aphanizomenon_flosaquae.
- **SEA format:** SEA images are 256×256 aspect-preserving letterboxes, padded with a background-grey fill.
- **Apparent pairing:** SEA file k appeared to correspond to SYKE file `_k`. This was judged by eye; no number was computed.

The audit below matches on content only. Name order is reported as a separate check.

### 2.2 ZooLake and ZooLake2.0 (byte level)

A recount of the stored run 111 MD5 table (`members.csv`), made 16 December 2026 while designing this run, found:

| ZooLake split | ZooLake2.0 split | Byte-identical images |
|---|---|---|
| test | test | 379 |
| test | training | 2,183 |
| test | validation | 129 |

**Manuscript error this reveals:** AIR drafts up to v0.5 say "the two tests share 2,183 images". That is wrong. 2,183 ZooLake test images occur in ZooLake2.0 training, and the two test sets share 379 byte-identical images. The text will be corrected whatever this run finds.

**Run 111 found no byte duplicates in three other places:**
- within any split;
- between a training split and its own test split;
- between ZooLake2.0 training and the OOD set.

## 3. Method (fixed here)

### 3.1 Canonical image

1. Convert to greyscale (8-bit).
2. Pad to a square with the median of the image's outermost pixel ring, keeping the content centred.
3. Resize with Lanczos.

SEA images are already square, so step 2 leaves them unchanged.

### 3.2 Perceptual hash (primary)

1. Resize the canonical image to 32×32.
2. Take the 2-D DCT-II (`scipy.fft.dctn`, norm "ortho").
3. Keep the top-left 8×8 block of coefficients.
4. Set a bit to 1 where a coefficient is above the median of the 63 non-DC coefficients. This gives a 64-bit hash.

Distance is the Hamming distance.

### 3.3 Embedding (secondary)

- **Encoder:** torchvision `swin_t`, using the local ImageNet weights `prelock/cache/torch/hub/checkpoints/swin_t-704ceda3.pth`, with the classification head removed. This gives 768 pooled features.
- **Input:** the canonical image resized to 224×224, repeated to 3 channels, with ImageNet normalisation.
- **Similarity:** cosine.

### 3.4 Matching

For every image in a query set:
- find its nearest neighbour in the reference set by Hamming distance;
- find its nearest neighbour by cosine, separately.

| Pair | Search |
|---|---|
| SEA IFCB → SYKE 2022 | within the same class name |
| ZooLake pairs | across all classes |

**Primary rule (pre-specified).** A query image is a **near-duplicate** if both of these hold:
- the Hamming distance to its pHash nearest neighbour is ≤ 10;
- the cosine similarity to that same reference image is ≥ 0.95.

### 3.5 Null (false-match rate)

The same nearest-neighbour search is run within each reference set, excluding the image itself:
- SYKE 2022 within class;
- ZooLake2.0 training against itself.

The share of reference images that meet the primary rule against a different image of the same set estimates how often distinct images pass the rule.

**Interpretation rule.**
- If the null share is below 5%, a cross-set match count is read as "the same image".
- If it is 5% or more, the count is reported only as "images of near-identical appearance", an upper bound on true overlap.

### 3.6 Pairs audited

**A. SEA IFCB (query) against SYKE 2022 (reference), 31 shared classes.** Report:
- the share of SEA images with a near-duplicate;
- the same within the four SYKE classes scored in run 119 (Chaetoceros_sp, Chaetoceros_sp_single, Pyramimonas_sp, Cryptophyceae-Teleaulax, Cryptomonadales, Centrales_sp, Skeletonema_marinoi, Cyclotella_choctawhatcheeana, where present in SEA);
- the share of matches whose SYKE file index equals the SEA file index (the name-order check).

**B. ZooLake test (query) against:**
1. ZooLake training (own training split);
2. ZooLake2.0 test;
3. ZooLake2.0 training.

**C. ZooLake2.0 test (query) against ZooLake2.0 training (own training split).**

**D. OOD set (query) against ZooLake2.0 training.**

For every pair, report:
- the number and share of query images that are near-duplicates;
- the subset that are byte-identical (MD5 from run 111, ZooLake pairs only);
- the subset of near-duplicates that are not byte-identical.

### 3.7 Reporting and consequences

**Outputs:**
- `metrics.json`
- `REPORT.md`
- per-pair match tables in `work/`, which are not tracked

**Histograms.** Hamming and cosine nearest-neighbour histograms are reported for every pair and for the nulls.

**What changes as a result:**
- **No score is recomputed.** Pairs B1 and C test whether the retrained-benchmark scores (WHOI22 is not involved) could be inflated by near-duplicates of training images in the test split. Any such inflation is reported as a caveat in the manuscript, not corrected.
- **Pair A** decides the wording of the SEA statement in Section 3.1: "re-encoded copy" if at least 95% of SEA images match; otherwise the measured share.

## 4. Stop rules

- **Unreadable images:** if more than 0.5% of the images in any set cannot be decoded, the run stops and reports.
- **Lock check:** if any input path fails the lock assertion, the run stops before reading.

## Erratum 1 (16 December 2026, committed before the second run)

The first execution of `run133.py` produced invalid output. It was looked at; it is kept in `work/first_run_invalid/` and is not reported as a result.

### 1. Decode failures (stop rule fired correctly)

- **What happened:** 10.33% of the ZooLake images failed to decode (5,884 of 56,964; ZooLake2.0 4,437, OOD 1,447). The 0.5% stop rule fired.
- **Cause:** the script shared one `ZipFile` handle across six reader threads. Concurrent reads of deflated members corrupt each other: zlib "invalid code lengths" errors and "Overlapped entries". The same images decode without error when read serially (200 of 200 checked).
- **Fix:** one handle per thread (`threading.local`). The ZooLake features are recomputed. The SEA and SYKE features had 0 failures and are kept.
- **Deviation:** the matching step was wrongly chained after the stopped feature step and ran on the failed rows. Its ZooLake numbers are invalid, because failed rows are blank and match one another.

### 2. Class-name mismatch

The SEA IFCB folder names use `_` where SYKE 2022 uses `-`. The four affected classes, 24,564 SEA images in total, found no partner and were skipped:
- `Cryptophyceae_Teleaulax`
- `Dolichospermum_Anabaenopsis`
- `Dolichospermum_Anabaenopsis_coiled`
- `Snowella_Woronichinia`

**Fix:** class names are compared after replacing `-` with `_`. This matches section 3.4's intent of within-class search over the 31 shared classes.

### 3. Observation from the invalid run (stated because it changes how the result is read)

For SEA file k against SYKE file `_k`, in two classes:

| Class | Pairs | pHash Hamming, median (p90) | Swin cosine, median (p10) |
|---|---|---|---|
| Aphanizomenon_flosaquae | 6,989 | 2 (6) | 0.81 (0.73) |
| Pyramimonas_sp | 1,224 | 2 (2) | 0.83 (0.78) |

So the Swin-T embedding of the canonical image is not stable under SEA's resize and re-encoding, and the pre-specified conjunctive rule (section 3.4) cannot detect resized copies.

**The primary rule is not changed.** It is run and reported as pre-specified.

### 4. Added analyses (labelled post hoc in every report; chosen after seeing the invalid output)

**P1. pHash-only rule.** Near-duplicate if the pHash nearest-neighbour Hamming distance is ≤ 10, with the same within-set null as section 3.5. It is reported for every pair beside the primary rule.

**P2. Name-index pairing (SEA only).** For every SEA image with a SYKE image of the same class and index:
- the Hamming and cosine distributions;
- the share of pairs at Hamming ≤ 10;
- the share whose pHash nearest neighbour is the index partner.

These analyses decide nothing about any model. They only decide the wording of the overlap statements.

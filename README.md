# MorphoShift: NAMED, a glass-box decision layer for IFCB plankton classification

This repository has the code, the run protocols and the result files behind the paper submitted to
*Artificial Intelligence Review* (Springer). The citation is added once the paper is published. This release (v3.2) is
archived in Zenodo: https://doi.org/10.5281/zenodo.25368499.

NAMED (named measurement additive model with estimated day priors) classifies Imaging FlowCytobot (IFCB)
plankton images. Its decision layer is an explainable boosting machine (EBM) over named
morphometric and shape measurements. It adds per-class offsets and a per-day prior correction. The image encoder,
the estimators and four residual components are opaque. On 17 sealed home days NAMED reached 90.65 macro-F1
(95% interval 87.15 to 93.70). NAMED was designed after the first sealed pass, so this score is a design-informed reuse
of those days (see the paper, Section 3.7).

In plain terms: the home data are 72 station days of IFCB images (MedPlanktonSet). Seventeen of those days were held back as a
sealed test and scored once with the first, prespecified model (87.45). NAMED was built later by the authors, who had seen
that score, so its 90.65 on the same days is not an independent held-out result. "Estimators" are regressors
that predict the named measurements from image features; the "residual" is four image-feature components that carry what
the named measurements miss.

**Start here:** `MorphoShift_Master/med_acceptance/runs/132_sealed_reuse_v3_2/REPORT.md` holds the headline result.

## Contents

- `MorphoShift_Master/morphoshift/`: the package. It covers data access, folds, the EBM head, views, metrics and tests. The
  decision-layer modules (measurements, offsets, prior correction) are withheld; see `WITHHELD.md`.
- `MorphoShift_Master/med_acceptance/runs/NNN_name/`: one folder per numbered run, in time order. Most runs hold:
  - `AMENDMENT.md`: the protocol, written and committed before any number was computed;
  - the run code;
  - `REPORT.md` and `metrics.json`.
- Key runs:
  - `121_sprint_protocol`: development of the per-day layer (arm A10), cross-validated on the 55-day pool.
  - `122_v3_freeze`: the v3 model freeze (protocol, report and `frozen.json`; the freeze script is withheld).
  - `126_v3_2_freeze`: the NAMED (v3.2) freeze; `v3_2_postproc.json` is the frozen correction layer (the freeze script is withheld).
  - `132_sealed_reuse_v3_2`: the scoring of NAMED on the sealed days.
  - Tests at other sites, on other benchmarks and on another instrument: `099_syke_confirmation`, `100_whoi_crosssite`,
    `110_whoi2014_temporal`, `111_zoolake`, `112_whoi22`, `119_syke2022_oneshot`, `120_daplankton_flowcam`,
    `123_uto2021_v3`, `125_syke2025_fresh`.
  - `133_overlap_audit`, `134_estimate_leakage`, `135_em_offset_order`: the overlap audit, the leakage control and the
    test of the order of the offsets and the per-day correction.

- The measurement library (`research/novelty_search/step3/` in the project) is withheld, so that folder is not in this
  repository; see `WITHHELD.md`.

Each frozen run has a `frozen.json` with the SHA-256 hashes of the code and model files it used, so anyone can check
that nothing changed after the freeze.

**What you can rerun.** Without the withheld code you can read every protocol and report, check the hashes and load
the trained models. You cannot recompute the named measurements, so you cannot refit or rescore NAMED.

### Not included

- The code that computes the measurement library and assembles the NAMED decision layer (12.7% of the project's Python
  lines). It is available on reasonable request from the corresponding author named in the paper. `WITHHELD.md` lists each file with its SHA-256 hash.

- Images and measurement tables. Get the images from their sources (below).
- Held-out prediction files and the per-crop measurement tables. They are available on reasonable request from the
  corresponding author named in the paper.
- Run 097 (the first sealed test), the split manifest and the sealed prediction file of run 132.

## The trained model

The model files are attached to this repository's GitHub Release as `MorphoShift_NAMED_model_v3.2.zip`:

| File | What it is |
|---|---|
| `v3_bundle.joblib` | the v3 model: the EBM, the residual Ridge and PCA components, offsets, the input layout and fill medians (run 122) |
| `v3_estimator_seed42.pt`, `..._seed43.pt`, `..._seed44.pt` | the concept estimators, one per seed (run 122) |
| `image_head.joblib` | the image-only head used as the comparator (run 122) |
| `v3_2_postproc.json` | the NAMED correction layer: temperature, class biases, alpha and offsets (run 126) |
| `frozen_run122.json`, `frozen_run126.json` | the freeze records, with SHA-256 hashes of every file |
| `SHA256SUMS.txt` | checksums of the files in the zip |

Check the files with `sha256sum -c SHA256SUMS.txt`. Then put them back in
`MorphoShift_Master/med_acceptance/runs/122_v3_freeze/`, and put `v3_2_postproc.json` in
`MorphoShift_Master/med_acceptance/runs/126_v3_2_freeze/`. The model files load with the packages in `requirements.txt`; computing
their input measurements needs the withheld library code.

The `.joblib` and `.pt` files use Python pickle, so load them only from this release. They need the package versions in `requirements.txt`.

## Setup

```
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt    # Windows; on Linux or macOS use .venv/bin/pip
```

The data location is set in `MorphoShift_Master/morphoshift/data.py` and `MorphoShift_Master/med_acceptance/dataset_path.py` (`DATA_ROOT`). Both still point to
the first author's machine. They are left unchanged so that their hashes match the `frozen.json` records. Edit
`DATA_ROOT` to your own copy of MedPlanktonSet. Other paths from the first author's machine appear inside run folders
for the same reason, and some run folders keep the author's working notes (for example `PLAN.md`, `RESUME.md`,
`PROGRESS.md`).

## Data sources

All image data are public:

- MedPlanktonSet (Mente et al. 2025): https://doi.org/10.5281/zenodo.15471023, CC BY 4.0
- SYKE 2022, Utö 2021 and SYKE 2025 (Kraft et al.)
- WHOI-Plankton (Sosik et al. 2015): https://doi.org/10.1575/1912/7341
- ZooLake and ZooLake2.0: https://doi.org/10.25678/0004DY and https://doi.org/10.25678/000C6M (no licence stated; used for evaluation only)
- DAPlankton (Eerola et al. 2024): https://doi.org/10.23729/32583bd0-38cd-4532-a8d6-fc9dc5967dce, CC BY 4.0

## Licence

The code is under the MIT licence (`LICENSE`). The data sets keep their own licences.

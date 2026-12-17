# Run 118: entries for the one-shot SYKE 2022 pass (`runs/117_phase_d_prep/score_syke.py`)

F1 scored: no

F1 failed the pre-registered adoption rule in run 116, so there is no F1 model, no F1 twin, no fine-tuned encoder and no F1 estimator. The F1 path of `score_syke.py` does not run; no second Swin pass is needed. The F1 and F1_TWIN entries of `PHASE_F` stay as placeholders or are set to `None` (both are skipped when F1 is not scored).

## Every model of the pass, in the order of `MODEL_ORDER`

| Order | Model | Files (under `MorphoShift_Master/med_acceptance/`) | Loader in `score_syke.py` | Own Swin pass |
|---|---|---|---|---|
| 1 | V2 (LIB-R4 v2) | `runs/108_lib_r4_v2_freeze/models.joblib`; run 044 `noise_seed42/43/44.pt` | `joblib.load`, `v2_inputs`, head `LIB_R4_v2`; estimates `ev.prior.forecast(models['ensemble'], ...)` | no |
| 2 | LIB_R4 | `runs/096_library_cbm/models.joblib`; run 044 ensemble | run 097 `ev.load_models` and `ev.predict_all` (key `LIB_R4`) | no |
| 3 | IMG092 | `runs/092_full_training/image_only.joblib` | run 097 `ev.load_models` and `ev.predict_all` (key `IMG092`) | no |
| 4 | F2 | `runs/118_phase_f_freeze/f2_bundle.joblib`; `f2_estimator_seed42/43/44.pt` | `PHASE_F['F2']`: `joblib.load`, head `LIB_R4_v2`, estimators `ev.blur.restore(path, 386, 16)` and `ev.prior.forecast`, then `v2_inputs` | no (first-pass features) |
| 5 | F2_TWIN | `runs/118_phase_f_freeze/f2_twin.joblib` | `PHASE_F['F2_TWIN']`: `joblib.load`, `predict_proba` on the first-pass features | no |
| 6 | F1 | none | not scored (F1 failed adoption) | not run |
| 7 | F1_TWIN | none | not scored | not run |
| 8 | REF044 (descriptive) | run 044 `matched_ebm.joblib`; run 044 ensemble | run 097 `ev.load_models` and `ev.predict_all` (key `REF044`) | no |
| 9 | LIB_R0 (descriptive) | `runs/096_library_cbm/models.joblib` (key `LIB_R0`) | run 097 `ev.load_models` and `ev.predict_all` (key `LIB_R0`) | no |

Files of models 1 to 3, 8 and 9 are hash-locked in run 108 and run 097 `frozen.json` and were re-verified by this run.

## PHASE_F entries for F2 (paths relative to the project root)

Replace the `F2` and `F2_TWIN` placeholders in `PHASE_F` with these values:

```python
{
    "F2": {
        "kind": "glass",
        "path": "MorphoShift_Master/med_acceptance/runs/118_phase_f_freeze/f2_bundle.joblib",
        "sha256": "c965505ad6bdfb4642c97d46abb280edc384c98afa9b1120d4c14b5c163d7d2b",
        "twin": "F2_TWIN",
        "estimators": [
            {
                "path": "MorphoShift_Master/med_acceptance/runs/118_phase_f_freeze/f2_estimator_seed42.pt",
                "sha256": "25695ba039970c85aab0a05d30969f6486f36ba3b5e8ce548e578ac9414bf4fe"
            },
            {
                "path": "MorphoShift_Master/med_acceptance/runs/118_phase_f_freeze/f2_estimator_seed43.pt",
                "sha256": "51e5c527d506512b336e3161f78d3832357c6d75fe74cccbd77f6e35fdce510d"
            },
            {
                "path": "MorphoShift_Master/med_acceptance/runs/118_phase_f_freeze/f2_estimator_seed44.pt",
                "sha256": "86c22feb10a99918be1b9581e6aa3073ebd7d264045e564e299bbdaff2a2715b"
            }
        ]
    },
    "F2_TWIN": {
        "kind": "twin",
        "path": "MorphoShift_Master/med_acceptance/runs/118_phase_f_freeze/f2_twin.joblib",
        "sha256": "606ce111e71ab5f7962afbaf5a7718a10733c3f2506ea54b3d14d551de471749"
    }
}
```

## How `score_syke.py` loads them
- `F2` (kind `glass`): `f2_bundle.joblib` is a run-108-format bundle with the same keys `v2_inputs` reads: `LIB_R4_v2` (the EBM head), `ridge`, `pca`, `names`, `library_columns`, `library_fill_median`, `swap` (FeretDiameter replaced by `qc_log_major_px`, with its fill median), `kept_input_columns`, `schema_23`, plus `training_rows` and descriptive keys. `predict` takes the head from `LIB_R4_v2`.
- **The F2 entry must carry `estimators`.** F2's Ridge, PCA and head were fitted on estimates from the F2 estimators (refitted on clean, noise and blur rows), not on the run 044 ensemble. With `estimators` present, `predict` hash-checks each file, loads it with the frozen `ev.blur.restore(path, 386, 16)` and forecasts with `ev.prior.forecast(ens, x, direct)` on the first-pass Swin features. The comment in `score_syke.py` saying that F2 uses the frozen run 044 estimators is wrong for this F2 and should be corrected when the entries are pasted.
- The estimator files are in the run 044 format written by `save_projection` (`network` state dict plus `center`, `scale`, `minimum`, `maximum`); this run checked that `restore` reloads each one and reproduces its predictions.
- `F2_TWIN` (kind `twin`): `f2_twin.joblib` is a scikit-learn pipeline (StandardScaler and LogisticRegression, run 092 recipe) with `predict_proba` over the 386 first-pass Swin features.
- Pass order as in the table above; F1 and F1_TWIN are not scored.

## SHA-256

| File | SHA-256 |
|---|---|
| `MorphoShift_Master/med_acceptance/runs/118_phase_f_freeze/f2_bundle.joblib` | `c965505ad6bdfb4642c97d46abb280edc384c98afa9b1120d4c14b5c163d7d2b` |
| `MorphoShift_Master/med_acceptance/runs/118_phase_f_freeze/f2_twin.joblib` | `606ce111e71ab5f7962afbaf5a7718a10733c3f2506ea54b3d14d551de471749` |
| `MorphoShift_Master/med_acceptance/runs/118_phase_f_freeze/f2_estimator_seed42.pt` | `25695ba039970c85aab0a05d30969f6486f36ba3b5e8ce548e578ac9414bf4fe` |
| `MorphoShift_Master/med_acceptance/runs/118_phase_f_freeze/f2_estimator_seed43.pt` | `51e5c527d506512b336e3161f78d3832357c6d75fe74cccbd77f6e35fdce510d` |
| `MorphoShift_Master/med_acceptance/runs/118_phase_f_freeze/f2_estimator_seed44.pt` | `86c22feb10a99918be1b9581e6aa3073ebd7d264045e564e299bbdaff2a2715b` |

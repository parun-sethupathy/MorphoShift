# Run 119: SYKE 2022 one-shot pass (dated amendment, 08 December 2026, 01:23 IST)

Written before any SYKE 2022 image is decoded, before any feature file of this run and before `metrics.json`. The desktop session accepted `117_phase_d_prep/PROTOCOL_SYKE2022_FINAL.md` with its decisions of 8 December 2026, verified the run 118 freeze (frozen.json 21/21, run 108 12/12) and gave the go for this pass to start once run 120 has exited (the user delegated all project decisions while away). The protocol below is binding; this header fixes what it left open.

## Models of the pass (this order)

1. `V2`, LIB-R4 v2 (run 108). 2. `LIB_R4` (run 096). 3. `IMG092`, the image-only head of run 092 (paired comparator). 4. `F2`, the Phase F F2 model frozen in run 118 (`f2_bundle.joblib` with its own three estimator files). 5. `F2_TWIN`, its image-only twin (`f2_twin.joblib`). Descriptive: 6. `REF044`. 7. `LIB_R0`.
F1 and its twin are **not scored**: F1 failed the adoption rule in run 116, and run 118 `SCORING_ENTRIES.md` says `F1 scored: no`. The F1 second Swin pass therefore does not run.
Verdicts: V2 minus IMG092 and F2 minus F2_TWIN (non-inferiority, margin -1.0 point); V2 minus LIB_R4 and F2 minus V2 (superiority); Tier B for V2 and F2; the 3-of-4 per-class sign rule for every better or worse verdict; the wider of the two intervals governs, and both are optimistic (about 114 samples behind the set).

## Scripts and the declared edits (made before this amendment)

`front117.py`, `libworker117.py` and `cpu_shim117.py` are byte-identical copies from run 117 (`cpu_shim117.py` is used only by `--smoke-uto`). `score_syke.py` is the run 117 file with two edits, both made before this amendment and before any SYKE 2022 decode:
1. The `PHASE_F` table is filled with the F2 and F2_TWIN entries of run 118 `SCORING_ENTRIES.md`, including F2's own estimators. F1 and F1_TWIN are set to `None`, and the comment that said F2 uses the run 044 estimators is corrected.
2. Order only: `predictions.csv` (every prediction of every model) is written to disk before any metric is computed, as the desktop session asked.
The full diff:

```diff
--- 117/score_syke.py
+++ 119/score_syke.py
@@ -60,18 +60,29 @@
 
-# Phase F models, filled by run 118's freeze amendment (paths relative to the project root). A glass-box entry is a
-# run-108-format bundle (keys LIB_R4_v2 or head, ridge, pca, names, library_columns, library_fill_median, swap,
-# kept_input_columns, schema_23); a twin entry is an image-only estimator with predict_proba over 386 Swin features.
-# F2 uses the frozen Swin front end and the frozen run 044 estimators. F1 changes the encoder: its entries add
-# "encoder" (a torch file {"blocks": state_dict of features[4:6]}, loaded with weights_only=True into the frozen
-# features[:6]) and, for the glass-box model, "estimators" (run 044 format files, one per seed, read by the frozen
-# `restore(path, 386, 16)`). The F1 path runs only if run 118's SCORING_ENTRIES.md says "F1 scored: yes" and lists the
-# SHA-256 of every F1 file; with "F1 scored: no" the F1 entries are not scored.
+# Phase F models, filled from run 118 SCORING_ENTRIES.md (run 119 edit, before the amendment; paths relative to the
+# project root). A glass-box entry is a run-108-format bundle (keys LIB_R4_v2 or head, ridge, pca, names,
+# library_columns, library_fill_median, swap, kept_input_columns, schema_23); a twin entry is an image-only estimator
+# with predict_proba over 386 Swin features. F2 and its twin read the first-pass (frozen) Swin features. F2 has its OWN
+# 16-concept estimators (run 118, refitted on clean, noise and blur rows, run 044 format, read by the frozen
+# `restore(path, 386, 16)`); its Ridge, PCA and head were fitted on their estimates, so the "estimators" key is required.
+# F1 failed adoption in run 116 ("F1 scored: no" in run 118 SCORING_ENTRIES.md), so F1 and F1_TWIN are None.
+_R118 = "MorphoShift_Master/med_acceptance/runs/118_phase_f_freeze/"
 PHASE_F = {
-    "F2": {"kind": "glass", "path": "<run 118>", "sha256": "<run 118>", "twin": "F2_TWIN"},
-    "F2_TWIN": {"kind": "twin", "path": "<run 118>", "sha256": "<run 118>"},
-    "F1": {"kind": "glass", "path": "<run 118>", "sha256": "<run 118>", "twin": "F1_TWIN",
-           "encoder": {"path": "<run 118>", "sha256": "<run 118>"},
-           "estimators": [{"path": "<run 118>", "sha256": "<run 118>"} for _ in range(3)]},
-    "F1_TWIN": {"kind": "twin", "path": "<run 118>", "sha256": "<run 118>",
-                "encoder": {"path": "<run 118>", "sha256": "<run 118>"}},
+    "F2": {
+        "kind": "glass",
+        "path": _R118 + "f2_bundle.joblib",
+        "sha256": "c965505ad6bdfb4642c97d46abb280edc384c98afa9b1120d4c14b5c163d7d2b",
+        "twin": "F2_TWIN",
+        "estimators": [
+            {"path": _R118 + "f2_estimator_seed42.pt", "sha256": "25695ba039970c85aab0a05d30969f6486f36ba3b5e8ce548e578ac9414bf4fe"},
+            {"path": _R118 + "f2_estimator_seed43.pt", "sha256": "51e5c527d506512b336e3161f78d3832357c6d75fe74cccbd77f6e35fdce510d"},
+            {"path": _R118 + "f2_estimator_seed44.pt", "sha256": "86c22feb10a99918be1b9581e6aa3073ebd7d264045e564e299bbdaff2a2715b"},
+        ],
+    },
+    "F2_TWIN": {
+        "kind": "twin",
+        "path": _R118 + "f2_twin.joblib",
+        "sha256": "606ce111e71ab5f7962afbaf5a7718a10733c3f2506ea54b3d14d551de471749",
+    },
+    "F1": None,
+    "F1_TWIN": None,
 }
@@ -474,2 +485,7 @@
     fek = {k: v[ok] for k, v in fe.items()}
+    # run 119 edit (order only): every prediction is written to disk before any metric is computed
+    pd.DataFrame({"member": rows.member, "folder": rows.folder, "med_class": rows.med, **{k: v for k, v in pred.items()},
+                  **{f"residual_share_{k}": np.round(v, 5) for k, v in shares.items()}, "gated": fek["gated"]}).to_csv(
+        HERE / "predictions.csv", index=False)
+    F.log("predictions.csv written", len(rows), "rows; computing metrics")
     res = score(rows, pred, proba, pcls, shares, fek, 2000, fentries)
@@ -479,5 +495,2 @@
                                       "note": "within-dataset stratified 60/20/20 split, weighted F1, test set half unclassifiable images; split not published; context only"}})
-    pd.DataFrame({"member": rows.member, "folder": rows.folder, "med_class": rows.med, **{k: v for k, v in pred.items()},
-                  **{f"residual_share_{k}": np.round(v, 5) for k, v in shares.items()}, "gated": fek["gated"]}).to_csv(
-        HERE / "predictions.csv", index=False)
     F.jwrite(HERE / "metrics.json", res)
```

Smoke test with the real run 118 files on the 20 Utö 2021 crops of run 099 (CPU, no SYKE 2022 image): `smoke_uto/smoke_report.json`. It ran with entries F2 and F2_TWIN, all seven comparisons ran, and the four run 097 models agree with run 099's predictions on 19, 20, 20 and 20 of 20 crops.

## Frozen files (SHA-256; `score_syke.py` re-checks runs 097 and 108 and every Phase F file at start; runs 108 and 118 `frozen.json` are also checked before and after)

| File | SHA-256 |
|---|---|
| `MorphoShift_Master/med_acceptance/runs/007_day_group_baseline/split_manifest.csv` | `cee2fa301502a8a16815a19f0e1f8afd04064cb20642797c920afd6131700161` |
| `MorphoShift_Master/med_acceptance/runs/020_concept_repair/concept_repair.py` | `73958d1d40ebb4233a6465f0bf172fefe323bc050e18537aeacb161effd95be6` |
| `MorphoShift_Master/med_acceptance/runs/021_layered_grid/grid_measurements.py` | `3f7f0e8ff3ebd82922b99ca4290f3d63c3346c192513a1674023fe90a4e589f3` |
| `MorphoShift_Master/med_acceptance/runs/023_grid_swin/extract.py` | `0f2694f44eefbe3ad12148ac11bc89f3c4a311d10f54198fa2bdacaa26055c32` |
| `MorphoShift_Master/med_acceptance/runs/023_grid_swin/grid_models.py` | `b75d2ebc1593fca9db00f64d542598ed974c28326d7d4c8d24fff8e9e205eb2c` |
| `MorphoShift_Master/med_acceptance/runs/026_concept_capacity/refine.py` | `bb7091cf81fe8fd786fa07cbc0f6169e771d908fed3038116612b884f23bd961` |
| `MorphoShift_Master/med_acceptance/runs/031_capture_stress/stress.py` | `154c8ea6663712c7949bbfc7c69574ebec2cecfa5baebb9c27583368e100bdf9` |
| `MorphoShift_Master/med_acceptance/runs/033_noise_filter/filter.py` | `1ed11d6ece178433a0ac427efc60f7f770e6aabfc6c440dd7cce0e0d5882ee1c` |
| `MorphoShift_Master/med_acceptance/runs/042_adaptive_cbm/run.py` | `54d41e75887a628d1039b92c5bf9259e1958eed65a3fb6bedeac4ccae0baff8f` |
| `MorphoShift_Master/med_acceptance/runs/044_noise_robustness/config.json` | `27bffb93098b5a29766fd34a782712872ef910d97d61e2ef109552e1233b6c3c` |
| `MorphoShift_Master/med_acceptance/runs/044_noise_robustness/matched_ebm.joblib` | `c475233e23ccb7638680764b13cc1d95d11f69d8900dec98b4587177b457e646` |
| `MorphoShift_Master/med_acceptance/runs/044_noise_robustness/noise_seed42.pt` | `ade3c6b0294eda6ebc81556f044e81c4b201f57be14a270e6820485b10fc63d0` |
| `MorphoShift_Master/med_acceptance/runs/044_noise_robustness/noise_seed43.pt` | `b5fd647f17a247e1bd6d7758a34575c97dd72889446da229e1ebd47611707d68` |
| `MorphoShift_Master/med_acceptance/runs/044_noise_robustness/noise_seed44.pt` | `8f3309c0c1c4a910b04a712777172a90c246f61ab19effe2d07a71b37186fec2` |
| `MorphoShift_Master/med_acceptance/runs/044_noise_robustness/run.py` | `2295c598df4df68978bb3c152ef95f8d9c59742b640ea6c4e467d31958776484` |
| `MorphoShift_Master/med_acceptance/runs/086_brightness_filter/no_gray_ebm.joblib` | `a3db0835366829f9dad1df67afbb563c644cf734504f430a8aed4a8263a7f9e5` |
| `MorphoShift_Master/med_acceptance/runs/090_prelock/image_only.joblib` | `c318c8ae247662452db2aff5cb50b7eb7154ab14b41a75805f116b2abeb49861` |
| `MorphoShift_Master/med_acceptance/runs/092_full_training/image_only.joblib` | `7fe00f4d1d3adab8e1c60fb8e4b452619e9f6d8a6bb4f6a55809f3eb7de26756` |
| `MorphoShift_Master/med_acceptance/runs/096_library_cbm/models.joblib` | `a21dfbd85fa6c7a7a2b15b67eb154d494b84cda3e8c85f433ff40248c4c24b48` |
| `MorphoShift_Master/med_acceptance/runs/097_reserved_test/AMENDMENT.md` | `b67a8da959a5f6dbdef8af1b70aae66ca206e645337e09256bb43e377c8915b5` |
| `MorphoShift_Master/med_acceptance/runs/097_reserved_test/evaluate.py` | `ed22580f99ee8876fcd4d3d1c34f5571005dee74b1a29d58dd0a70b81b6a8aa4` |
| `MorphoShift_Master/prelock/cache/torch/hub/checkpoints/swin_t-704ceda3.pth` | `704ceda373461b0a224fcdddd75cd2a5e9f8064512ed47adbddef7f343fd147b` |
| `research/novelty_search/step3/library.py` | `56867d331c1454a4d95ac9cd0e411ccceb16e9413ef1d13db011f3ad61242d2c` |
| `DATA_ROOT/FeaturesV2.zip` | `63e3dc62b4d53f0a47cb76d2321fecf9d494239e9c95da2be6163f2af5bfd0ba` |
| `DATA_ROOT/FeaturesV4.zip` | `7bd56e876de3a598cd69557d2a76fb1d6d4a1a68ec13d47089a618c76d39e6d4` |
| `MorphoShift_Master/med_acceptance/runs/108_lib_r4_v2_freeze/AMENDMENT.md` | `c75df6b651c79b226d97900ae270216296575a37a7646345e6d7a8437bb719dc` |
| `MorphoShift_Master/med_acceptance/runs/108_lib_r4_v2_freeze/run.py` | `b88f49268a2e6b10ca6aa99dd1bdd3a53d18499911e54074ec0f060f5463f066` |
| `MorphoShift_Master/med_acceptance/runs/108_lib_r4_v2_freeze/models.joblib` | `73e148a792e772ab665da0e8e0dd83131304ebe13ee963779f150b6639140e40` |
| `MorphoShift_Master/med_acceptance/runs/105_glass_box_ablation/run.py` | `3ec9b43edc9b0fd19ec9e16d96bad08f22f4c6837e86cd1f15f7b16270d22e6f` |
| `MorphoShift_Master/med_acceptance/runs/103_measurement_repair/run.py` | `c059808b13152a20e04efdc86f52f426b476af4ca6ccbcaf9d492a54efa6e73e` |
| `MorphoShift_Master/med_acceptance/runs/103_measurement_repair/library_v3.py` | `b1467b7273cb437b9f315e4c3f1c3f6ce445257aca052558f0460c4a37019394` |
| `research/novelty_search/step3/library.py` | `56867d331c1454a4d95ac9cd0e411ccceb16e9413ef1d13db011f3ad61242d2c` |
| `research/novelty_search/step3/pilots.py` | `deb069a8642820b45e92492e7d5a49e2e4556b26ed9ef95022e0e70d5adefd44` |
| `MorphoShift_Master/med_acceptance/runs/097_reserved_test/evaluate.py` | `ed22580f99ee8876fcd4d3d1c34f5571005dee74b1a29d58dd0a70b81b6a8aa4` |
| `MorphoShift_Master/med_acceptance/runs/108_lib_r4_v2_freeze/work/equiv_clean.npz` | `ae2eb13b02399a995ddd2a1c3510cdbc7d08c9aca794a0b364c7cb898f383f61` |
| `MorphoShift_Master/med_acceptance/runs/108_lib_r4_v2_freeze/work/equiv_noise03.npz` | `8d6473996649560ed29916dd988b8ad08d1127dd51c2f0240908ff9c6a648dd7` |
| `MorphoShift_Master/med_acceptance/runs/108_lib_r4_v2_freeze/work/g8_corr.json` | `d1029768f5ad6231af81559e6f1ab477909209c2ee200225c9537bf02de1334b` |
| `MorphoShift_Master/med_acceptance/runs/118_phase_f_freeze/AMENDMENT.md` | `4b7c82196328283b58b494c5d5c26c0ad434395dabf4a7012b55003b0b5a7c47` |
| `MorphoShift_Master/med_acceptance/runs/118_phase_f_freeze/run.py` | `1d0a3bdf55be582f0d17cfed18755be9ea3691386725c10070f59b5f4eb74478` |
| `MorphoShift_Master/med_acceptance/runs/118_phase_f_freeze/f2_bundle.joblib` | `c965505ad6bdfb4642c97d46abb280edc384c98afa9b1120d4c14b5c163d7d2b` |
| `MorphoShift_Master/med_acceptance/runs/118_phase_f_freeze/f2_twin.joblib` | `606ce111e71ab5f7962afbaf5a7718a10733c3f2506ea54b3d14d551de471749` |
| `MorphoShift_Master/med_acceptance/runs/118_phase_f_freeze/f2_estimator_seed42.pt` | `25695ba039970c85aab0a05d30969f6486f36ba3b5e8ce548e578ac9414bf4fe` |
| `MorphoShift_Master/med_acceptance/runs/118_phase_f_freeze/f2_estimator_seed43.pt` | `51e5c527d506512b336e3161f78d3832357c6d75fe74cccbd77f6e35fdce510d` |
| `MorphoShift_Master/med_acceptance/runs/118_phase_f_freeze/f2_estimator_seed44.pt` | `86c22feb10a99918be1b9581e6aa3073ebd7d264045e564e299bbdaff2a2715b` |
| `MorphoShift_Master/med_acceptance/runs/115_phase_f2_augmentation/run.py` | `cce785df69d8b5c46724ff528ffa48788bcf45f769675b7cb29ea28feadbaf5d` |
| `MorphoShift_Master/med_acceptance/runs/115_phase_f2_augmentation/viewlib.py` | `f55bbc2bfe3436bcf001730db25b8dc7f6aa052946c7b27fedeacd243c0f4418` |
| `MorphoShift_Master/med_acceptance/runs/115_phase_f2_augmentation/AMENDMENT.md` | `36167ef7de40b9375b7e2aab36fe9854656646da443d4946994d6c35da6af9f5` |
| `MorphoShift_Master/med_acceptance/runs/105_glass_box_ablation/run.py` | `3ec9b43edc9b0fd19ec9e16d96bad08f22f4c6837e86cd1f15f7b16270d22e6f` |
| `MorphoShift_Master/med_acceptance/runs/108_lib_r4_v2_freeze/run.py` | `b88f49268a2e6b10ca6aa99dd1bdd3a53d18499911e54074ec0f060f5463f066` |
| `MorphoShift_Master/med_acceptance/runs/116_phase_f1_finetune/run.py` | `9e0bffd27bfc9fdf5407ac8f26aa5f5baf6f661debdd73e81ba046fb24227d3f` |
| `MorphoShift_Master/med_acceptance/runs/116_phase_f1_finetune/ftlib.py` | `780a09b6c3796987dc09d171bd7446263a89cc6d4a66773b8ed9bf3195c02791` |
| `MorphoShift_Master/med_acceptance/runs/115_phase_f2_augmentation/work/x_noise_tr.npz` | `3d08c198c934c4b9c191c686daab5a81dc05a58c8434c251e459c5149c5bd81f` |
| `MorphoShift_Master/med_acceptance/runs/115_phase_f2_augmentation/work/x_blur_tr.npz` | `7bc81ddf867f0bf29ad9ef7a3b57f3b53e8f0e7ba23c21770c7002f38ff0411c` |
| `MorphoShift_Master/med_acceptance/runs/115_phase_f2_augmentation/work/lib_noise_tr.npz` | `6149e4953ca4104c5907aaf21efdec26043df6d082aed20b4e2c9253f9c9ea44` |
| `MorphoShift_Master/med_acceptance/runs/115_phase_f2_augmentation/work/lib_blur_tr.npz` | `fed4886558bbca549fc110342cdc624376cb8fce36dce6b57db3cccfded9f1fc` |
| `MorphoShift_Master/med_acceptance/runs/115_phase_f2_augmentation/work/estimate_f2_clean.npz` | `82fea4939cb647cf66490a9ff39ac77fbcaf375f267a512ed5b312f2f0f61ddf` |
| `MorphoShift_Master/med_acceptance/runs/115_phase_f2_augmentation/work/estimate_f2_noise_tr.npz` | `842dec9c7437e14a6a8aa209db2c29eba6d3d06da1db2b42e3c35538c7c3d847` |
| `MorphoShift_Master/med_acceptance/runs/115_phase_f2_augmentation/work/estimate_f2_blur_tr.npz` | `73812434cdcfd84efb37393e917feb0986029efb2f3d11127a8b387275d1c657` |

Run 117 member list `syke2022_members.csv` `5702168b1f86b6dbac75cee331aa8cdb3f630cd14decec399366379543ec4fab`; overlap list `syke2022_overlap_drop.csv` `a5c1d3f7397d29c75a181ab55680143f031160c6b5e70b9e62b3244b79cd4109`; run 118 `SCORING_ENTRIES.md` `edb85ee095b830932d286a71f79c7879b078c7791c8ece5d6a17e080e91e565c`; run 118 `frozen.json` `6ca846804a0e2087aae265a07a1ac9112b50709a519011e4811bb0a068aad358`.

---


**FINAL, to be copied into the scoring run's AMENDMENT.md.** Written in run 117 (7 to 8 December 2026) from the run 113 draft `PROTOCOL_D_SYKE2022.md`. Every open item of the draft's section 10 is closed below, using the desktop session's decisions of 7 December 2026 (brief `research/phase_d_prep_brief.md`; the user delegated all decisions while away) and the member-list facts in `SYKE_MEMBERS.md`. No SYKE 2022 image has been decoded. The scoring run's amendment must carry a date and time older than its first feature file and than its `metrics.json`. The only item left for the scoring run is filling the `<run 118>` placeholders (section 3). The desktop session reviewed run 117 on 8 December 2026 and settled its four open points (bootstrap and sign rule, Tier B, GPU timing, F1 front end); they are written into sections 3, 7, 8 and 9.

## 1. Purpose and the one-shot rule

SYKE-plankton_IFCB_2022 is the confirmation set for the frozen models: it is scored **once**, in a single pass, with every model and metric declared here, and everything is reported whatever it shows. After the pass, it is no longer clean held-out data for any model chosen after seeing its numbers. DAPlankton SEA IFCB holds the same images (re-encoded copies of 31 of its classes, `SYKE_MEMBERS.md`), so the pass also uses up SEA IFCB as an independent test.

## 2. Data (member-list facts, run 117)

- `external_data/SYKE_2022/phytoplankton_labeled.zip`, MD5 `7fadc894fa922a4e770937c9fb2ac08e` (equals the download record; `score_syke.py` re-checks it). 63,074 PNG images (8-bit grey, native IFCB crop sizes) in 50 class folders under `labeled_20201020/`, plus the info PDF. No `Unclassifiable` folder, so there is no open-set analysis.
- Origin (info PDF): IFCB at Utö, 2017 and 2018 (62 samples), and ferrybox samples run in the laboratory, 2016 and 2019 (52 samples). This is a curated labelled set (Kraft et al. 2022 trained their CNN on it), not a run of whole natural samples, and the class mix is the curators'.
- **File names carry no sample, bin or date** (`<old class>_<n>.png`), and the PNG and zip time stamps are export dates. Images cannot be assigned to samples.
- Member list and hashes: `runs/117_phase_d_prep/syke2022_members.csv`, SHA-256 `5702168b1f86b6dbac75cee331aa8cdb3f630cd14decec399366379543ec4fab`. Overlap drop list: `syke2022_overlap_drop.csv`, SHA-256 `a5c1d3f7397d29c75a181ab55680143f031160c6b5e70b9e62b3244b79cd4109` (header only; 0 rows). `score_syke.py` refuses to run if either hash differs.

## 3. Models (one pass, this order; all zero-shot; nothing fitted, calibrated or thresholded on SYKE 2022)

1. **LIB-R4 v2** (`V2`): run 108 `models.joblib` (SHA-256 `73e148a792e772ab665da0e8e0dd83131304ebe13ee963779f150b6639140e40`, hash-locked with 11 other files in `108_lib_r4_v2_freeze/frozen.json`). Inputs are built from the bundle exactly as run 108 built its estimate view. Run 117 checked this: `score_syke.v2_inputs` reproduces run 108's matrix on all 27,385 Med training crops with maximum difference 0.0 (`v2_inputs_check_out.json`).
2. **LIB-R4** (`LIB_R4`): run 096 bundle through run 097 `evaluate.predict_all`, as in run 099.
3. **Image-only** (`IMG092`): run 092 head, the paired comparator.
4. **Phase F models frozen in run 118:** `F2` (F2 model) and `F2_TWIN` (its image-only twin), always; `F1` and `F1_TWIN` only if F1 passes adoption in run 116. Paths and SHA-256: `<run 118>`. Run 118 fills them in its freeze amendment and in the `PHASE_F` table of `score_syke.py`, and writes `SCORING_ENTRIES.md` in its folder, with exactly one line `F1 scored: yes` or `F1 scored: no` and the SHA-256 of every Phase F file. Required formats:
   - A glass-box model is a bundle in run 108 format (keys `LIB_R4_v2` or `head`, `ridge`, `pca`, `names`, `library_columns`, `library_fill_median`, `swap`, `kept_input_columns`, `schema_23`).
   - A twin is an image-only estimator with `predict_proba` over 386 Swin features.
   - F2 and its twin use the frozen Swin front end and the frozen run 044 estimators.
   - **F1 front end (second pass).** F1 changes the encoder, so each F1 entry also names an `encoder` file: a torch file `{"blocks": state_dict of features[4:6]}`, loaded with `weights_only=True` into the frozen `features[:6]`. The F1 glass-box entry also names its 16-concept `estimators` (run 044 format, one file per seed, read by the frozen `restore(path, 386, 16)`). For each distinct F1 encoder, `score_syke.py` runs a second Swin pass over the same crops through the frozen `prior.encode` (same preparation, fp16 rounding and image-size columns). The F1 glass-box model then gets its estimates from its own estimators and its residual from its own features; the F1 twin reads its own features. Library columns and direct measurements are shared. A crop that fails in either pass is dropped from every model.
   - **Gate.** The F1 path runs only if `SCORING_ENTRIES.md` says `F1 scored: yes` and lists the SHA-256 of every F1 file (bundle, encoder, estimators); `--full` refuses to start if this does not match the `PHASE_F` table. With `F1 scored: no`, the F1 entries are ignored. `--full` also refuses to start without `SCORING_ENTRIES.md` or with unfilled F2 entries.
   - Run 117 tested the F1 path (`score_syke.py --selftest-f1`, `smoke_uto/selftest_f1/selftest_report.json`). With the frozen encoder's own blocks, the frozen run 044 estimators, the run 108 bundle and the run 092 head standing in for the F1 files, the second pass reproduced the first exactly (maximum difference 0.0), and the stand-in F1 and F1 twin predicted exactly as V2 and IMG092 on all 20 Utö crops. This tests the plumbing only. The smoke test with the real run 118 files comes after run 118 (section 9).
5. Descriptive: **REF044** and **LIB-R0**. Both are among the run 097 frozen files and verified at start (`frozen checks ok: 097 23 108 12` in the smoke log).

The run refuses to start if any file in run 097 `frozen.json` (except the two recorded-feature data entries, never read here) or run 108 `frozen.json` differs. The front end is computed live from the image (grey `L`): Swin features, direct measurements with the run 044 noise gate, library columns plus `qc_log_major_px`. There are no recorded IFCB features, so no intervened variant is computed.

## 4. Class mapping (fixed here, before any decode)

Rule of run 099: a folder is mapped only where the taxon lies inside the definition of one Med class. Everything else is excluded, not scored and not used as a negative. Predictions of any other Med class count as wrong. Full table with reasons: `SYKE2022_MAPPING.csv`.

| Med class | SYKE 2022 folders | Images |
|---|---|---:|
| Chaetoceros_spp | Chaetoceros_sp (1,382), Chaetoceros_sp_single (213) | 1,595 |
| Pyramimonas_spp | Pyramimonas_sp | 1,224 |
| Cryptophyceae | Cryptophyceae-Teleaulax (6,830), Cryptomonadales (713) | 7,543 |
| Centric_diatoms | Centrales_sp (480), Skeletonema_marinoi (4,128), Thalassiosira_levanderi (2,537), Cyclotella_choctawhatcheeana (102), Melosira_arctica (43) | 7,290 |

Total 17,652 images, 4 Med classes, the same ten folders as run 099. **`Prorocentrum_cordatum` (276) has a folder this year but is not mapped**: the only Med Prorocentrum class is *P. redfieldii*, a different species (same reasoning as *T. levanderi* not going to `Thalassiosira_gravida`). `Beads` are excluded. Sensitivity **S1** (descriptive): drop `Centric_diatoms`, score the three genus-level classes only.

## 5. Cleaning

As run 099: every member's MD5 comes from the run 117 member list; same bytes with the same label keep the first path in sorted order; same bytes with conflicting labels (including an excluded folder) drop all copies (run 117 found no duplicate bytes at all); crops the image loader or the measurement code cannot process are logged and dropped from every model; a class needs at least 30 cleaned crops to enter the macro average; no size filter. Byte-hash overlap with Utö 2021 and with DAPlankton SEA IFCB: 0 images (run 117), so nothing is dropped for overlap. As decided, no pHash is run. Content copies in SEA IFCB therefore stay undetected. That does not matter for leakage, because no model in the pass ever saw a DAPlankton SEA image.

## 6. Metrics

Primary: macro-F1 over the eligible mapped classes, with predictions outside them counted as wrong. Also reported: accuracy, balanced accuracy, ECE (15 bins) and Brier score over all 15 predicted classes, per-class recall and F1, Bray-Curtis on the class histogram, the confusion matrix against all 15 predicted classes, the share of predictions outside the mapped classes, the prediction distribution per SYKE folder, the residual decision share (V2, LIB-R4 and each Phase F glass-box model), the library NaN rate, and the noise-gated share. S1 as above.

## 7. Intervals (changed from the draft: SYKE 2022 has no sample bins)

The bin bootstrap of the draft cannot be run, because no image can be assigned to a sample (section 2). Two paired bootstraps are computed instead, each with 2,000 draws, seed 42, 2.5% and 97.5% quantiles, draws shared across models, and the corrected handling of run 099 section 4.1 (predictions outside the mapped classes stay in the confusion matrix as an "other" column):

1. **Image bootstrap:** images resampled. It treats crops as independent, which they are not (many crops come from one of about 114 samples), so it is too narrow.
2. **File-index block bootstrap:** blocks of 100 consecutive file indices within one file-name prefix, resampled whole. If the indices follow export order, a block holds crops from few samples. This is an assumption, not a known fact.

**The wider interval governs** (accepted by the desktop session, 8 December 2026). A comparison is judged on the governing interval: the lower of the two lower bounds and the higher of the two upper bounds. About 114 samples lie behind the 17,652 mapped crops, and neither interval can resample whole samples, so **both intervals are optimistic** (too narrow). The report must say so next to every interval.

## 8. Criteria (decided 7 December 2026)

- **Cross-site claim (non-inferiority):** LIB-R4 v2 matches the image-only head if the governing lower bound of (V2 minus IMG092) macro-F1 is above **-1.0 point**.
- **Repair confirmation:** the governing lower bound of (V2 minus LIB-R4) is above **0**. Phase C found no difference between the two, so a null result is expected and is reported as such.
- **Tier B target:** V2 macro-F1 of at least **0.82** (point estimate; intervals reported; kept by the desktop session on 8 December 2026 with this caveat). Caveat: Kraft's 0.82 is a weighted F1 on their natural-sample evaluation set (59 samples, Utö 2021, per `research/literature/datasets_protocols.md`), not a macro-F1 on four mapped classes of a curated set, so meeting or missing it compares two different measures.
- **Each Phase F glass-box model:** the same two comparisons, against its own twin (non-inferiority, margin -1.0) and against LIB-R4 v2 (superiority, lower bound above 0), and the same Tier B check.
- **Per-class sign rule (desktop session, 8 December 2026).** Any "better" or "worse" verdict also needs the per-class F1 difference to have the same sign in at least 3 of the 4 mapped classes; otherwise the verdict is **inconclusive**. This covers repair confirmation and a failure of non-inferiority. Verdicts, as computed by `score_syke.verdict`:
  - Non-inferiority comparisons (V2 minus IMG092; each Phase F glass-box model minus its twin): governing lower bound above -1.0 gives "non-inferior". Otherwise the verdict is "worse" if at least 3 of 4 per-class differences are negative, else "inconclusive".
  - Superiority comparisons (V2 minus LIB-R4; each Phase F glass-box model minus V2): governing lower bound above 0 gives "better" (repair confirmed) if at least 3 of 4 per-class differences are positive, else "inconclusive". Governing upper bound below 0 gives "worse" if at least 3 of 4 are negative, else "inconclusive". Otherwise "no difference shown".
  - "Passes" means "non-inferior" or "better". If a class falls below 30 crops, the rule becomes at least 75% of the scored classes, rounded up.
- Descriptive, no pass/fail: LIB-R4 minus IMG092, V2 minus REF044, V2 minus LIB-R0, S1, the accuracy differences.
- **Kraft's 0.95** is quoted as context only. Their split (stratified 60/20/20 by class, paper section 2.2.1) was not published as files, indices or a seed, so it cannot be recovered. Their F1 is a weighted average, and their test set was padded 50/50 with unclassifiable images.
- No multiplicity adjustment. Every outcome is reported, whichever way it goes.

## 9. Procedure

1. Run 118 freezes the Phase F models and fills the `PHASE_F` table (and its paths in section 3).
2. The scoring run copies `score_syke.py`, `front117.py` and `libworker117.py` from run 117 into its own folder, unchanged except for the `PHASE_F` table, and writes `AMENDMENT.md` = this protocol plus the filled table and the date. Its `config.json` records the SHA-256 of all three scripts and the amendment.
3. Proof script (`hash ok 28 bad 0`, `compile ok`) and the run 108 `frozen.json` check, before and after.
4. After run 118: `score_syke.py --smoke-uto` again with the filled `PHASE_F` table and `SCORING_ENTRIES.md` (20 Utö 2021 crops from run 099 data; never SYKE 2022). This smoke test runs the real Phase F files, including the F1 second pass if F1 is listed, and `--selftest-f1` is repeated. Then `score_syke.py --full`, once. **The full pass needs the GPU**: the frozen Swin encoder and estimators are hard-wired to CUDA (RTX 4050). The pass waits for runs 116 and 118 and for the desktop session's go (run 119). The CPU copy of those functions in `cpu_shim117.py` is for smoke tests only and is never used by `--full`.
5. A crashed pass may be resumed from completed feature chunks, with unchanged code. No mapping, threshold, model or code path is changed after any SYKE 2022 number is seen. `--full` refuses to start if `metrics.json` exists.
6. Expected size: 17,652 crops (run 099 took about 37,000 crops in one GPU pass).

## 10. Closed open items (draft section 10)

| Item | Closed as |
|---|---|
| 1 Folder list, counts, layout | 50 folders, 63,074 images; layout `labeled_20201020/<folder>/<old class>_<n>.png`, not the Utö 2021 bin layout (`SYKE_MEMBERS.md`) |
| 2 Mapping | Section 4 and `SYKE2022_MAPPING.csv`, fixed before any decode |
| 3 Unclassifiable | No such folder; no open-set analysis |
| 4 Archive MD5; SMHI/SYKE copy | MD5 matches the download record; no local SMHI copy exists (run 051 streamed a different release) |
| 5 Overlap with Utö 2021 and SEA IFCB | 0 byte matches each. SEA IFCB is a resized copy of 31 classes (identical counts); irrelevant to leakage; no pHash, as decided |
| 6 Kraft's split | Not recoverable; 0.95 is context only (weighted F1, padded test set) |
| 7 Margin | Non-inferiority, -1.0 point macro-F1 |
| 8 Phase F in the same pass | Yes: F2 pair always, F1 pair only if it passes adoption |
| new: grouping | No sample ids (about 114 samples behind the set); image and file-index block bootstraps, the wider governs, intervals optimistic (section 7); accepted 8 December 2026 |
| new: verdict rule | Better/worse verdicts need the same sign in at least 3 of 4 per-class F1 differences, else inconclusive (section 8) |
| new: F1 front end | Second Swin pass in `score_syke.py`, gated by run 118 `SCORING_ENTRIES.md`; self-tested (section 3) |

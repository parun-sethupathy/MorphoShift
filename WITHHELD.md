# Withheld code

The code that computes the measurement library and assembles the NAMED decision layer is not in this public release.
It is available on reasonable request from the corresponding author named in the paper.

The public release holds 36,372 of the project's 41,683 lines of Python (87.3%). The 23 withheld files hold
5,311 lines (12.7%). Their SHA-256 hashes are listed below, so a copy obtained on request can be checked
against the files that produced the paper's results. The hashes of the frozen runs' code are also in each run's `frozen.json`.

What is withheld:
- the measurement library and its helpers (`research/novelty_search/step3/`), with its later extensions (run 103
  `library_v3.py`, run 130 `chain_setae.py`);
- the decision-layer modules of the package: arm assembly, chain, colony and symmetry measurements, pair features,
  per-class offsets and the per-day prior correction;
- the run 121 arms adopted in NAMED (A5, per-class offsets; A6, eight-view features);
- the v3 and NAMED freeze scripts (runs 122 and 126; their `frozen.json`, protocols and reports stay public);
- the unit tests of the withheld modules.

The trained model files in the GitHub Release load with the public packages in `requirements.txt`. Computing their
input measurements needs the withheld library code.

| File | Lines | SHA-256 |
|---|---|---|
| `research/novelty_search/step3/library.py` | 315 | `56867d331c1454a4d95ac9cd0e411ccceb16e9413ef1d13db011f3ad61242d2c` |
| `research/novelty_search/step3/pilots.py` | 618 | `deb069a8642820b45e92492e7d5a49e2e4556b26ed9ef95022e0e70d5adefd44` |
| `MorphoShift_Master/morphoshift/arms.py` | 435 | `9e970428124834784a932efc18b17c3013644b66ccf029659426fa6547eed910` |
| `MorphoShift_Master/morphoshift/prior_shift.py` | 109 | `c5ccf091620d8c0ae7078e01298a560ad7924960cfa1f03acc708ae25d5bf6eb` |
| `MorphoShift_Master/morphoshift/measure.py` | 149 | `55c340d2ce203ebbe9d14385232441ff11d75c91e416262c728cf0d6691768dc` |
| `MorphoShift_Master/morphoshift/pairs.py` | 160 | `7d062b268f34d1cca0f3af8d98e89076efcdab5af341a6fa3e59094aed3effc1` |
| `MorphoShift_Master/morphoshift/families.py` | 167 | `f60c2c3c663e6fe58c13cd218f0fc238715a7a9b9d1ea8102901fb5523c941ae` |
| `MorphoShift_Master/morphoshift/offsets.py` | 67 | `45e54a2b1f97147d83886216e2c92048be20aaed358f96e0417a6d5253981957` |
| `MorphoShift_Master/med_acceptance/runs/121_sprint_protocol/run_a5.py` | 410 | `6784868559c9ec4d5f86ae09cdc29692995dc0d9050659ef8e69c007e80d79cc` |
| `MorphoShift_Master/med_acceptance/runs/121_sprint_protocol/run_a6.py` | 497 | `13b8f1b616a6317c52c38a32b268711e2bb0d41f942b349f02280c6696f21b5e` |
| `MorphoShift_Master/med_acceptance/runs/122_v3_freeze/run.py` | 592 | `95b18294b93ff27b2d0bf085318d23a3b9b1f7b497796d1b3b23b1b3c22acb2a` |
| `MorphoShift_Master/med_acceptance/runs/126_v3_2_freeze/run.py` | 313 | `c3eb49dbe93c1764fbd076a91bb2e5a8e2aead06fdbbf1059b40dabda6218693` |
| `MorphoShift_Master/morphoshift/tests/test_a10.py` | 105 | `1083a6dbf0492c3b2f2e032bb7814236edf61a95ae19b885bb1e13ef8da68333` |
| `MorphoShift_Master/morphoshift/tests/test_a7.py` | 75 | `4d6301ae1f187bcec6c5cd3b1f5fc55fcf4b608c5440c60161cdb8c2e3baac44` |
| `MorphoShift_Master/morphoshift/tests/test_a9.py` | 110 | `586adfe68899ecd410c9094e274f9cf476293b29f6ab4c9a875d5263043d7b63` |
| `MorphoShift_Master/morphoshift/tests/test_arms.py` | 114 | `5aba3729bbe3eef15f6773afe30b3ea201de5ffc261ce144a0ab52fa337142f3` |
| `MorphoShift_Master/morphoshift/tests/test_capture.py` | 66 | `9a53f399079ec324a7b77857f38dedc814c118994ceffa6a0fba6651cd1606a2` |
| `MorphoShift_Master/morphoshift/tests/test_families.py` | 130 | `414ba7be6bae69a0626312671fe55f8b38aab08f64933b91f841bd551d8de0ee` |
| `MorphoShift_Master/morphoshift/tests/test_offsets.py` | 67 | `7df1f881ba8ab33f78c0ad8595a263ccf4c99bc8494a221e473af199a2bc19ba` |
| `MorphoShift_Master/morphoshift/tests/test_stack.py` | 75 | `f96d8c681b98c2f343c7cfea943b12aac50d721b2fa2e4627b8548a185e2eec0` |
| `MorphoShift_Master/morphoshift/tests/test_views.py` | 78 | `95fab67924691b1f2ff676be001d2ae795e96d75f163fce1b3d9fc6a83d9d6c6` |
| `MorphoShift_Master/med_acceptance/runs/103_measurement_repair/library_v3.py` | 457 | `b1467b7273cb437b9f315e4c3f1c3f6ce445257aca052558f0460c4a37019394` |
| `MorphoShift_Master/med_acceptance/runs/130_chain_setae_g3/chain_setae.py` | 202 | `091905599218f87419379c75456dfee5cd0610f49607d694538d1f52dd2215d1` |

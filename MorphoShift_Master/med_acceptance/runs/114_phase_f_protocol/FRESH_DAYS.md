# FRESH_DAYS: Med station-days never used (metadata only)

Run 114, written 6 December 2026. Source: run 007 `split_manifest.csv` and the Zenodo `list_of_images.csv` (ROI, class, station). **No image was decoded and no reserved-test image was opened.** Script: `work/audit.py`, `work/audit2.py`.

## Result

- The Zenodo list holds 77,271 crops on 76 station-days and 139 classes. The run 007 manifest uses 48,206 crops of the 15 modelled classes on 72 station-days (42 train, 13 development, 17 reserved test). Every manifest day appears in the list, and no day has mixed roles.
- **Fresh days (never in the manifest): 4 days, 162 crops, of which 0 belong to the 15 modelled classes.** They cannot serve as a labelled held-out set.
- A further 28,903 crops sit on already-used days but belong to the other 124 classes (outside the 15-class label space); they are not fresh days and were never scored.
- Conclusion: **no fresh Med days exist for confirmation.** Plan section 4 item 3(i) is empty; the only clean held-out set left is SYKE 2022 (one shot), as already assumed in ordering (b).

## The four unused days

| Station-day | Crops | Of 15 modelled classes | Classes present (count) |
|---|---|---|---|
| Ammontatura 20250204 | 33 | 0 | Ciliates (21); Rhabdosphaera_clavigera (4); Bacteriastrum_spp (1); Chaetoceros_peruvianus (1); Chaetoceros_protuberans_Chaetoceros_didymus (1); Dactyliosolen_blavyanus (1); Dictyocha_fibula (1); Guinardia_striata_Dactyliosolen_phuketensis (1); Naked_dinoflagellates (1); Trieres_mobiliensis (1) |
| LTER-MC 20230907 | 3 | 0 | Ciliates (2); Pyrophacus_horologium (1) |
| LTER-MC 20241212 | 18 | 0 | Copepod_nauplii (16); Copepod_copepodites (1); Phaeocystis_jahnii (1) |
| Sarno river 20250203 | 108 | 0 | Ciliates (97); Cylindrotheca_closterium-like (2); Dictyocha_fibula (2); Rhabdosphaera_clavigera (2); Lithodesmium_variabile (1); Oxytoxum_cf._variabile (1); Phaeocystis_jahnii (1); Umbilicosphaera_sibogae (1); Warnowia_polyphemus (1) |

## Used days, for reference

| Role | Days | Crops of the 15 classes |
|---|---|---|
| development | 13 | 9,598 |
| reserved_test | 17 | 11,223 |
| train | 42 | 27,385 |

Per-day, per-class counts of the used days are in the run 007 manifest and are not repeated here.

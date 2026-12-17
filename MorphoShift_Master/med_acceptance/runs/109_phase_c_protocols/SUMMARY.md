# SUMMARY: Phase C step 1 (external benchmark survey and draft protocols)

6 December 2026. Nothing downloaded, decoded for scoring, fitted or scored. All protocols are drafts, not pre-registered.

## What can be matched

| Benchmark | Exact match? | Why |
|---|---|---|
| **WHOI 2014 temporal** | **No, approximate** | Same instrument, site and test year (27 test days, 27,330 plankton images plus 266,156 `mix` and 36,346 `detritus`). The local training pool (2006 to 2013: 458,635 images, 81 classes) has no `mix`/`detritus`, is about a third of the plankton ROIs and has a different class set than the paper's 70. The paper does not publish its absent-class rule, whether `mix` counts is not stated, and it has no tables. 0.27 / 0.42 are therefore indicative. Closing the `mix` gap needs pre-2014 zips from WHOI (download) |
| **WHOI22** | **Exact only with a download** | The 6,600 images are from 2004 to 2005; the local zips start in 2006, so a local rebuild is "approximate WHOI22" only. The official split very probably sits in Sosik & Olson's two journal supplements (contents unverified, Wiley blocked) |
| **ZooLake** | **Exact if the record ships the split files; not local** | 35 classes, 70:15:15; 111 shipped features (not 110); the roadmap's 0.768 is the best of four seeds (mean about 0.75, ensemble 0.762) |
| **ZooLake2 OOD** | Exact if the cell lists are in the record or code | 10 day cells; target 0.61 is the macro-OOD F1. BEsT's OOD numbers were used for model selection, so our zero-shot run is cleaner than the number it is compared with |

## Corrections to the roadmap and notes
1. ZooLake DOI is 10.25678/0004DY; 10.25678/000C6M is ZooLake2.
2. ZooLake: 111 features, MLP 0.768 is the best seed.
3. Orenstein 2015 has no numbered tables; "daily F1" is per class per day, averaged, with the absent-class rule unpublished.
4. WHOI22 images predate the local zips.
5. Run 100 timing: 0.078 s per crop end to end on IFCB-size crops (0.7 s only for Med-size crops).

## Open decisions (details in each protocol)
1. WHOI `mix`/`detritus`: exclude (recommended, plankton-only) now; add pre-2014 `mix` later if the zips are approved.
2. Training cap: 2,000 per class (80,095 images, about 3 h) recommended, 5,000 as sensitivity.
3. Input policy: head trained on estimates (recommended); recorded-feature variant only if IFCB feature files are approved.
4. G1 monotone pairs: off for the primary number everywhere; a WHOI variant with the 4 to 5 pairs that have a counterpart (Chaetoceros, Leptocylindrus, Rhizosolenia, Pyramimonas); none for ZooLake.
5. Daily-F1 rule D1 (union of true and predicted classes) as primary, D2 and D3 sensitivities.
6. ZooLake estimators: drop (LIB-D) as primary, frozen zero-shot estimators as secondary.
7. WHOI22: obtain the supplements (user reads the terms) or keep it approximate and unscored against 0.900.
8. Name LIB-R4 v2 as the model under test, LIB-R4 as secondary.

## Recommended order of work
1. **ZooLake and ZooLake2** (downloads 4 and 5, free, no terms expected; about 1 h of front end at 0.1 s per crop). They test library transfer first and the data are the cleanest.
2. **WHOI 2014** plankton-only, cap 2,000, estimates, no new downloads (about 3 h plus EBM fits that are not timed yet; run chunked in the background).
3. **WHOI22**, after downloads 3b and 3 if approved; otherwise a pilot labelled "approximate WHOI22" with no target claim.
4. **Follow-ups only if the user approves:** pre-2014 `mix`/`detritus` (comparable daily F1), IFCB feature files (recorded-feature variant).

Before any scoring: a pilot EBM fit at 80 classes and 80,000 rows to time it (not done here), one dated amendment per benchmark, and a decision on the open items above.

Files: `DATA_SURVEY.md`, `LITERATURE_PROTOCOLS.md`, `FEASIBILITY.md`, `PROTOCOL_WHOI2014.md`, `PROTOCOL_WHOI22.md`, `PROTOCOL_ZOOLAKE.md`, `DOWNLOADS.md`; scripts `survey_members.py`, `survey_tables.py`, `survey_days.py`, `cap_sizes.py`; tables `members_*.csv`, `table_*.md`.

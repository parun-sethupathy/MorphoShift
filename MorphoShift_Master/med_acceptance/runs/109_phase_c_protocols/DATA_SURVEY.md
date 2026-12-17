# DATA_SURVEY: member lists of the two local WHOI zips

Date: 6 December 2026. Member lists only (zip directory: names and byte sizes). No image was extracted or decoded. Scripts in this folder: `survey_members.py` (counts per zip/class/instrument/year, bins), `survey_tables.py` (pivot tables), `survey_days.py` (per-day statistics and the train/test class table). Outputs: `members_summary.csv`, `members_bins.csv`, `table_*.md`. Run with `prelock/.venv/Scripts/python.exe -I -B <script> <project_dir> <run_dir>`.

## Headline facts

| Fact | Value |
|---|---|
| `whoi_plankton_2014_kaggle.zip` | 329,832 PNG, 94 class folders, year 2014 only, 27 distinct days (day of year 2 to 360), 136 sample bins. `mix` 266,156 and `detritus` 36,346 are included. Non-mix, non-detritus: 27,330 (IFCB5 20,560; IFCB1 6,770). IFCB1 on 8 days, IFCB5 on 19 days |
| `whoi_plankton_kaggle_v2.zip` | 481,082 PNG, 81 class folders, 2006 to 2014, no `mix`, `detritus`, `bead`, `bad`, `spore`, `pollen` or interaction folders. IFCB1 only until 2009, IFCB5 from 2010 |
| Overlap | The 2014 images in the all-years zip (22,447) are the same file names as in the 2014 zip: the per-class 2014 counts agree exactly (ratio 1.000 on every shared class). No file name occurs in two class folders |
| Years 2006 to 2013 (training pool for Orenstein-style protocol) | 458,635 images in 81 classes, all from the all-years zip |
| Per-year images | 2006 28,976; 2007 54,692; 2008 57,998; 2009 66,902; 2010 76,842; 2011 66,812; 2012 51,685; 2013 54,728; 2014 22,447 |
| Per-day load in the 2014 zip | median 12,889 images per day (mostly `mix`); excluding mix and detritus: min 8, median 867, max 2,990; classes present per day (excl. mix, detritus): min 2, median 36, max 53 |

## What this means for the published protocol

- The local pool is **not the full WHOI-Plankton set**. The paper cites 3.4 M labelled ROIs in 70 classes; the Kaggle v2 zip has 0.48 M images with `mix` and `detritus` removed. The 2014 zip is complete for 2014 in the sense that it has mix (266 k) and detritus (36 k), but there is **no pre-2014 `mix` or `detritus` locally**. A classifier trained on 2006 to 2013 from the zips therefore cannot learn those two classes except by borrowing them from 2014 (which would leak the test year). See `PROTOCOL_WHOI2014.md`.
- The class sets differ: 81 training classes, 78 of which have at least 30 training images and any 2014 test image. 15 folders exist only in the 2014 zip (`mix`, `detritus`, `mix_elongated`, `Ciliate_mix`, `other_interaction`, `spore`, `bead`, `bad`, `Didinium_sp`, `Cochlodinium`, `pollen`, `Euplotes_sp`, `Akashiwo`, `Strombidium_capitatum`, `G_delicatula_detritus`); the all-years zip has two folders absent from 2014 (`Gonyaulax`, `Strombidium_wulffi`).
- Day structure for the "daily" metric: the day of year is in the file name, so 27 test days can be formed without any new data.
- Provenance and licence (Kaggle mirrors, licence Unknown): see `external_data/WHOI_Kaggle_PROVENANCE.md`.

## Table A: all-years zip, images per class by year and by instrument (sorted by total)

| class | 2006 | 2007 | 2008 | 2009 | 2010 | 2011 | 2012 | 2013 | 2014 | total | IFCB1 | IFCB5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Leptocylindrus | 10,167 | 15,830 | 14,657 | 10,051 | 33,646 | 20,237 | 5,351 | 11,505 | 4,246 | 125,690 | 89,172 | 36,518 |
| dino30 | 2,694 | 2,542 | 6,761 | 7,517 | 4,454 | 7,658 | 6,344 | 5,932 | 3,816 | 47,718 | 30,150 | 17,568 |
| Chaetoceros | 2,805 | 3,404 | 4,888 | 4,094 | 9,063 | 4,169 | 8,282 | 8,381 | 1,871 | 46,957 | 25,142 | 21,815 |
| Rhizosolenia | 681 | 6,881 | 5,749 | 4,329 | 5,854 | 6,319 | 5,829 | 2,791 | 2,199 | 40,632 | 27,499 | 13,133 |
| Guinardia_delicatula | 1,386 | 6,935 | 2,707 | 7,394 | 4,588 | 7,492 | 3,967 | 2,850 | 949 | 38,268 | 23,845 | 14,423 |
| Cerataulina | 601 | 1,606 | 2,582 | 6,279 | 519 | 851 | 4,738 | 4,098 | 412 | 21,686 | 12,300 | 9,386 |
| Cylindrotheca | 423 | 670 | 1,953 | 4,750 | 2,937 | 1,415 | 3,095 | 3,244 | 2,345 | 20,832 | 11,322 | 9,510 |
| Skeletonema | 1,026 | 736 | 1,834 | 3,297 | 2,761 | 1,331 | 2,105 | 4,022 | 342 | 17,454 | 8,392 | 9,062 |
| Thalassiosira | 888 | 1,675 | 1,951 | 1,954 | 936 | 970 | 1,542 | 2,559 | 664 | 13,139 | 9,819 | 3,320 |
| Dactyliosolen | 442 | 1,282 | 2,627 | 899 | 2,069 | 3,807 | 715 | 647 | 532 | 13,020 | 6,927 | 6,093 |
| Dinobryon | 181 | 1,139 | 518 | 984 | 1,677 | 1,360 | 687 | 409 | 588 | 7,543 | 4,716 | 2,827 |
| Corethron | 366 | 1,477 | 366 | 917 | 675 | 1,074 | 370 | 694 | 447 | 6,386 | 4,562 | 1,824 |
| DactFragCerataul | 665 | 1,511 | 683 | 762 | 54 | 608 | 239 | 1,209 | 175 | 5,906 | 4,694 | 1,212 |
| Thalassionema | 1,537 | 1,395 | 763 | 698 | 468 | 545 | 95 | 103 | 35 | 5,639 | 4,872 | 767 |
| pennate | 466 | 461 | 797 | 797 | 747 | 526 | 613 | 576 | 330 | 5,313 | 3,484 | 1,829 |
| Ditylum | 14 | 714 | 918 | 1,927 | 729 | 468 | 67 | 107 | 217 | 5,161 | 4,327 | 834 |
| Pseudonitzschia | 221 | 240 | 669 | 418 | 337 | 385 | 1,217 | 242 | 578 | 4,307 | 2,260 | 2,047 |
| Prorocentrum | 216 | 125 | 1,040 | 381 | 1,001 | 414 | 128 | 538 | 168 | 4,011 | 2,286 | 1,725 |
| Mesodinium_sp | 676 | 650 | 712 | 596 | 96 | 150 | 211 | 266 | 107 | 3,464 | 3,071 | 393 |
| Guinardia_striata | 262 | 224 | 164 | 1,413 | 64 | 199 | 312 | 149 | 447 | 3,234 | 2,170 | 1,064 |
| G_delicatula_parasite | 41 | 423 | 458 | 680 | 64 | 909 | 296 | 37 | 57 | 2,965 | 1,676 | 1,289 |
| Tintinnid | 73 | 601 | 865 | 737 | 177 | 202 | 56 | 95 | 68 | 2,874 | 2,491 | 383 |
| Phaeocystis | 7 | 41 | 36 | 1,413 | 81 | 735 | 4 | 6 | 65 | 2,388 | 1,587 | 801 |
| Dictyocha | 355 | 453 | 409 | 242 | 127 | 528 | 81 | 102 | 61 | 2,358 | 1,685 | 673 |
| Pleurosigma | 168 | 571 | 402 | 397 | 235 | 291 | 58 | 45 | 100 | 2,267 | 1,809 | 458 |
| Eucampia | 319 | 108 | 76 | 101 | 75 | 1,367 | 69 | 32 | 44 | 2,191 | 1,006 | 1,185 |
| Thalassiosira_dirty | 448 | 193 | 194 | 199 | 98 | 234 | 228 | 399 | 190 | 2,183 | 1,615 | 568 |
| flagellate_sp3 | 5 | 1 | 6 | 143 | 53 | 311 | 257 | 952 | 177 | 1,905 | 307 | 1,598 |
| Asterionellopsis | 42 | 47 | 338 | 292 | 115 | 196 | 163 | 532 | 128 | 1,853 | 1,005 | 848 |
| Laboea_strobila | 97 | 365 | 102 | 556 | 222 | 86 | 20 | 13 | 9 | 1,470 | 1,390 | 80 |
| Chaetoceros_didymus_flagellate | 0 | 0 | 3 | 0 | 161 | 0 | 1,251 | 11 | 1 | 1,427 | 1,254 | 173 |
| Heterocapsa_triquetra | 199 | 198 | 78 | 66 | 86 | 84 | 568 | 67 | 67 | 1,413 | 1,218 | 195 |
| Guinardia_flaccida | 31 | 396 | 86 | 241 | 90 | 127 | 228 | 48 | 43 | 1,290 | 843 | 447 |
| Chaetoceros_pennate | 17 | 48 | 34 | 73 | 330 | 72 | 264 | 126 | 6 | 970 | 483 | 487 |
| pennates_on_diatoms | 8 | 13 | 12 | 22 | 363 | 110 | 199 | 100 | 24 | 851 | 347 | 504 |
| Ceratium | 103 | 28 | 154 | 172 | 124 | 93 | 89 | 15 | 6 | 784 | 611 | 173 |
| Euglena | 99 | 75 | 98 | 123 | 49 | 7 | 193 | 101 | 19 | 764 | 655 | 109 |
| diatom_flagellate | 10 | 72 | 142 | 80 | 57 | 54 | 222 | 67 | 24 | 728 | 475 | 253 |
| Strombidium_morphotype1 | 74 | 96 | 156 | 183 | 44 | 52 | 31 | 43 | 47 | 726 | 575 | 151 |
| Coscinodiscus | 77 | 80 | 96 | 140 | 61 | 152 | 30 | 58 | 17 | 711 | 462 | 249 |
| Gyrodinium | 8 | 30 | 133 | 84 | 114 | 73 | 25 | 152 | 58 | 677 | 392 | 285 |
| Paralia | 49 | 136 | 136 | 118 | 83 | 74 | 28 | 29 | 13 | 666 | 541 | 125 |
| Proterythropsis_sp | 3 | 83 | 103 | 118 | 88 | 22 | 49 | 125 | 74 | 665 | 461 | 204 |
| Ephemera | 139 | 118 | 61 | 83 | 71 | 106 | 17 | 15 | 23 | 633 | 517 | 116 |
| Pyramimonas_longicauda | 44 | 45 | 42 | 107 | 43 | 3 | 190 | 121 | 21 | 616 | 522 | 94 |
| Gonyaulax | 2 | 0 | 483 | 78 | 1 | 0 | 0 | 0 | 0 | 564 | 564 | 0 |
| kiteflagellates | 220 | 2 | 0 | 0 | 23 | 174 | 102 | 0 | 4 | 525 | 491 | 34 |
| Chrysochromulina | 131 | 63 | 61 | 10 | 25 | 49 | 94 | 34 | 48 | 515 | 405 | 110 |
| Chaetoceros_didymus | 19 | 4 | 15 | 52 | 38 | 67 | 89 | 207 | 11 | 502 | 205 | 297 |
| G_delicatula_external_parasite | 23 | 87 | 59 | 72 | 22 | 65 | 34 | 62 | 9 | 433 | 319 | 114 |
| Delphineis | 27 | 16 | 24 | 51 | 7 | 119 | 33 | 69 | 55 | 401 | 196 | 205 |
| Katodinium_or_Torodinium | 19 | 43 | 56 | 47 | 50 | 51 | 37 | 61 | 31 | 395 | 257 | 138 |
| Leptocylindrus_mediterraneus | 4 | 18 | 0 | 0 | 269 | 1 | 69 | 0 | 31 | 392 | 109 | 283 |
| Tontonia_gracillima | 4 | 31 | 57 | 44 | 31 | 13 | 26 | 144 | 11 | 361 | 178 | 183 |
| Dinophysis | 49 | 58 | 22 | 40 | 112 | 30 | 21 | 12 | 13 | 357 | 305 | 52 |
| Licmophora | 20 | 52 | 47 | 88 | 38 | 34 | 9 | 11 | 14 | 313 | 257 | 56 |
| Strombidium_morphotype2 | 35 | 116 | 26 | 27 | 4 | 15 | 31 | 45 | 12 | 311 | 254 | 57 |
| Lauderia | 3 | 203 | 7 | 10 | 18 | 48 | 0 | 5 | 1 | 295 | 250 | 45 |
| clusterflagellate | 165 | 36 | 6 | 9 | 38 | 6 | 21 | 2 | 7 | 290 | 259 | 31 |
| Pseudochattonella_farcimen | 0 | 14 | 0 | 16 | 54 | 14 | 47 | 67 | 71 | 283 | 143 | 140 |
| Chaetoceros_other | 5 | 17 | 59 | 9 | 49 | 17 | 99 | 12 | 9 | 276 | 178 | 98 |
| Ditylum_parasite | 2 | 9 | 158 | 30 | 10 | 12 | 6 | 9 | 22 | 258 | 211 | 47 |
| Strobilidium_morphotype1 | 14 | 29 | 38 | 94 | 17 | 15 | 10 | 25 | 8 | 250 | 204 | 46 |
| Leegaardiella_ovalis | 10 | 29 | 57 | 86 | 8 | 22 | 25 | 5 | 3 | 245 | 197 | 48 |
| pennate_morphotype1 | 0 | 0 | 5 | 4 | 1 | 1 | 189 | 20 | 18 | 238 | 225 | 13 |
| Strombidium_inclinatum | 9 | 10 | 56 | 86 | 9 | 10 | 10 | 26 | 6 | 222 | 179 | 43 |
| amoeba | 14 | 8 | 3 | 11 | 9 | 9 | 13 | 81 | 71 | 219 | 73 | 146 |
| Amphidinium_sp | 0 | 12 | 22 | 10 | 5 | 8 | 56 | 31 | 66 | 210 | 50 | 160 |
| dino_large1 | 0 | 0 | 0 | 5 | 130 | 3 | 15 | 22 | 5 | 180 | 87 | 93 |
| Strombidium_wulffi | 8 | 11 | 30 | 65 | 12 | 7 | 10 | 14 | 0 | 157 | 133 | 24 |
| Strombidium_oculatum | 13 | 39 | 33 | 25 | 12 | 2 | 7 | 12 | 9 | 152 | 130 | 22 |
| Chaetoceros_flagellate | 3 | 20 | 24 | 9 | 24 | 6 | 31 | 28 | 4 | 149 | 95 | 54 |
| Emiliania_huxleyi | 3 | 0 | 0 | 0 | 1 | 95 | 3 | 38 | 8 | 148 | 12 | 136 |
| Cerataulina_flagellate | 6 | 0 | 22 | 8 | 16 | 6 | 41 | 38 | 5 | 142 | 81 | 61 |
| Pleuronema_sp | 8 | 7 | 8 | 28 | 9 | 13 | 21 | 10 | 11 | 115 | 85 | 30 |
| Strombidium_conicum | 14 | 13 | 21 | 13 | 12 | 4 | 1 | 7 | 2 | 87 | 76 | 11 |
| Odontella | 5 | 15 | 14 | 18 | 18 | 8 | 0 | 5 | 3 | 86 | 72 | 14 |
| Parvicorbicula_socialis | 0 | 1 | 5 | 1 | 2 | 4 | 3 | 4 | 58 | 78 | 13 | 65 |
| Protoperidinium | 0 | 4 | 5 | 3 | 54 | 6 | 1 | 2 | 3 | 78 | 67 | 11 |
| zooplankton | 2 | 4 | 7 | 19 | 3 | 9 | 8 | 6 | 5 | 63 | 48 | 15 |
| Stephanopyxis | 6 | 3 | 9 | 7 | 25 | 3 | 0 | 1 | 3 | 57 | 51 | 6 |
| ALL | 28,976 | 54,692 | 57,998 | 66,902 | 76,842 | 66,812 | 51,685 | 54,728 | 22,447 | 481,082 | 311,396 | 169,686 |

## Table B: 2014 zip, images per class by instrument (sorted by total), and number of bins

| class | IFCB1 | IFCB5 | total | bins |
|---|---|---|---|---|
| mix | 65,019 | 201,137 | 266,156 | 71 |
| detritus | 10,710 | 25,636 | 36,346 | 71 |
| Leptocylindrus | 779 | 3,467 | 4,246 | 63 |
| dino30 | 1,909 | 1,907 | 3,816 | 70 |
| mix_elongated | 564 | 2,964 | 3,528 | 69 |
| Cylindrotheca | 402 | 1,943 | 2,345 | 65 |
| Rhizosolenia | 169 | 2,030 | 2,199 | 58 |
| Chaetoceros | 681 | 1,190 | 1,871 | 68 |
| Ciliate_mix | 517 | 557 | 1,074 | 99 |
| Guinardia_delicatula | 29 | 920 | 949 | 77 |
| Thalassiosira | 243 | 421 | 664 | 66 |
| Dinobryon | 50 | 538 | 588 | 46 |
| Pseudonitzschia | 22 | 556 | 578 | 51 |
| Dactyliosolen | 327 | 205 | 532 | 44 |
| Guinardia_striata | 11 | 436 | 447 | 28 |
| Corethron | 112 | 335 | 447 | 37 |
| Cerataulina | 169 | 243 | 412 | 49 |
| Skeletonema | 102 | 240 | 342 | 49 |
| pennate | 115 | 215 | 330 | 58 |
| Ditylum | 6 | 211 | 217 | 29 |
| other_interaction | 40 | 171 | 211 | 53 |
| Thalassiosira_dirty | 6 | 184 | 190 | 30 |
| flagellate_sp3 | 18 | 159 | 177 | 31 |
| DactFragCerataul | 7 | 168 | 175 | 24 |
| Prorocentrum | 91 | 77 | 168 | 37 |
| Asterionellopsis | 19 | 109 | 128 | 37 |
| Mesodinium_sp | 21 | 86 | 107 | 41 |
| Pleurosigma | 5 | 95 | 100 | 30 |
| Proterythropsis_sp | 19 | 55 | 74 | 27 |
| Pseudochattonella_farcimen | 0 | 71 | 71 | 18 |
| amoeba | 12 | 59 | 71 | 27 |
| Tintinnid | 24 | 44 | 68 | 35 |
| Heterocapsa_triquetra | 25 | 42 | 67 | 19 |
| Amphidinium_sp | 1 | 65 | 66 | 14 |
| Phaeocystis | 0 | 65 | 65 | 15 |
| Dictyocha | 30 | 31 | 61 | 27 |
| Parvicorbicula_socialis | 0 | 58 | 58 | 16 |
| Gyrodinium | 7 | 51 | 58 | 30 |
| G_delicatula_parasite | 0 | 57 | 57 | 27 |
| Delphineis | 3 | 52 | 55 | 18 |
| Chrysochromulina | 36 | 12 | 48 | 16 |
| Strombidium_morphotype1 | 16 | 31 | 47 | 20 |
| Eucampia | 5 | 39 | 44 | 16 |
| Guinardia_flaccida | 2 | 41 | 43 | 18 |
| Thalassionema | 1 | 34 | 35 | 22 |
| Leptocylindrus_mediterraneus | 5 | 26 | 31 | 7 |
| Katodinium_or_Torodinium | 15 | 16 | 31 | 18 |
| pennates_on_diatoms | 7 | 17 | 24 | 13 |
| diatom_flagellate | 4 | 20 | 24 | 13 |
| Ephemera | 4 | 19 | 23 | 14 |
| spore | 4 | 18 | 22 | 14 |
| Ditylum_parasite | 0 | 22 | 22 | 11 |
| Pyramimonas_longicauda | 21 | 0 | 21 | 5 |
| Euglena | 7 | 12 | 19 | 13 |
| pennate_morphotype1 | 13 | 5 | 18 | 9 |
| Coscinodiscus | 4 | 13 | 17 | 10 |
| bead | 1 | 16 | 17 | 11 |
| Licmophora | 8 | 6 | 14 | 12 |
| Paralia | 0 | 13 | 13 | 10 |
| Dinophysis | 7 | 6 | 13 | 11 |
| Strombidium_morphotype2 | 3 | 9 | 12 | 6 |
| Chaetoceros_didymus | 7 | 4 | 11 | 7 |
| Pleuronema_sp | 11 | 0 | 11 | 11 |
| Tontonia_gracillima | 7 | 4 | 11 | 6 |
| bad | 1 | 9 | 10 | 9 |
| Chaetoceros_other | 3 | 6 | 9 | 7 |
| G_delicatula_external_parasite | 0 | 9 | 9 | 7 |
| Strombidium_oculatum | 4 | 5 | 9 | 9 |
| Laboea_strobila | 5 | 4 | 9 | 7 |
| Strobilidium_morphotype1 | 4 | 4 | 8 | 7 |
| Emiliania_huxleyi | 0 | 8 | 8 | 4 |
| clusterflagellate | 1 | 6 | 7 | 5 |
| Didinium_sp | 5 | 2 | 7 | 7 |
| Strombidium_inclinatum | 1 | 5 | 6 | 6 |
| Ceratium | 0 | 6 | 6 | 6 |
| Chaetoceros_pennate | 1 | 5 | 6 | 3 |
| Cerataulina_flagellate | 0 | 5 | 5 | 1 |
| zooplankton | 2 | 3 | 5 | 5 |
| dino_large1 | 4 | 1 | 5 | 3 |
| kiteflagellates | 4 | 0 | 4 | 4 |
| Cochlodinium | 3 | 1 | 4 | 4 |
| Chaetoceros_flagellate | 3 | 1 | 4 | 3 |
| pollen | 0 | 4 | 4 | 4 |
| Stephanopyxis | 0 | 3 | 3 | 2 |
| Leegaardiella_ovalis | 0 | 3 | 3 | 3 |
| Euplotes_sp | 1 | 2 | 3 | 3 |
| Protoperidinium | 0 | 3 | 3 | 3 |
| Odontella | 1 | 2 | 3 | 3 |
| Strombidium_conicum | 1 | 1 | 2 | 2 |
| Chaetoceros_didymus_flagellate | 0 | 1 | 1 | 1 |
| Akashiwo | 1 | 0 | 1 | 1 |
| Lauderia | 0 | 1 | 1 | 1 |
| G_delicatula_detritus | 1 | 0 | 1 | 1 |
| Strombidium_capitatum | 1 | 0 | 1 | 1 |

## Table C: train pool (2006 to 2013, all-years zip) against test year (2014 zip), with number of 2014 days on which the class occurs

| class | train 2006-2013 (all-years zip) | 2014 test (2014 zip) | days present 2014 |
|---|---|---|---|
| mix | 0 | 266,156 | 23 |
| detritus | 0 | 36,346 | 23 |
| Leptocylindrus | 121,444 | 4,246 | 22 |
| dino30 | 43,902 | 3,816 | 23 |
| mix_elongated | 0 | 3,528 | 23 |
| Cylindrotheca | 18,487 | 2,345 | 22 |
| Rhizosolenia | 38,433 | 2,199 | 21 |
| Chaetoceros | 45,086 | 1,871 | 23 |
| Ciliate_mix | 0 | 1,074 | 23 |
| Guinardia_delicatula | 37,319 | 949 | 22 |
| Thalassiosira | 12,475 | 664 | 23 |
| Dinobryon | 6,955 | 588 | 19 |
| Pseudonitzschia | 3,729 | 578 | 19 |
| Dactyliosolen | 12,488 | 532 | 16 |
| Guinardia_striata | 2,787 | 447 | 11 |
| Corethron | 5,939 | 447 | 14 |
| Cerataulina | 21,274 | 412 | 17 |
| Skeletonema | 17,112 | 342 | 20 |
| pennate | 4,983 | 330 | 22 |
| Ditylum | 4,944 | 217 | 14 |
| other_interaction | 0 | 211 | 22 |
| Thalassiosira_dirty | 1,993 | 190 | 12 |
| flagellate_sp3 | 1,728 | 177 | 14 |
| DactFragCerataul | 5,731 | 175 | 13 |
| Prorocentrum | 3,843 | 168 | 15 |
| Asterionellopsis | 1,725 | 128 | 17 |
| Mesodinium_sp | 3,357 | 107 | 19 |
| Pleurosigma | 2,167 | 100 | 17 |
| Proterythropsis_sp | 591 | 74 | 11 |
| Pseudochattonella_farcimen | 212 | 71 | 9 |
| amoeba | 148 | 71 | 13 |
| Tintinnid | 2,806 | 68 | 19 |
| Heterocapsa_triquetra | 1,346 | 67 | 8 |
| Amphidinium_sp | 144 | 66 | 7 |
| Phaeocystis | 2,323 | 65 | 7 |
| Dictyocha | 2,297 | 61 | 15 |
| Parvicorbicula_socialis | 20 | 58 | 6 |
| Gyrodinium | 619 | 58 | 17 |
| G_delicatula_parasite | 2,908 | 57 | 9 |
| Delphineis | 346 | 55 | 9 |
| Chrysochromulina | 467 | 48 | 9 |
| Strombidium_morphotype1 | 679 | 47 | 14 |
| Eucampia | 2,147 | 44 | 8 |
| Guinardia_flaccida | 1,247 | 43 | 10 |
| Thalassionema | 5,604 | 35 | 10 |
| Katodinium_or_Torodinium | 364 | 31 | 11 |
| Leptocylindrus_mediterraneus | 361 | 31 | 4 |
| diatom_flagellate | 704 | 24 | 8 |
| pennates_on_diatoms | 827 | 24 | 8 |
| Ephemera | 610 | 23 | 9 |
| spore | 0 | 22 | 7 |
| Ditylum_parasite | 236 | 22 | 4 |
| Pyramimonas_longicauda | 595 | 21 | 3 |
| Euglena | 745 | 19 | 9 |
| pennate_morphotype1 | 220 | 18 | 6 |
| bead | 0 | 17 | 6 |
| Coscinodiscus | 694 | 17 | 7 |
| Licmophora | 299 | 14 | 8 |
| Paralia | 653 | 13 | 7 |
| Dinophysis | 344 | 13 | 5 |
| Strombidium_morphotype2 | 299 | 12 | 4 |
| Chaetoceros_didymus | 491 | 11 | 6 |
| Pleuronema_sp | 104 | 11 | 2 |
| Tontonia_gracillima | 350 | 11 | 4 |
| bad | 0 | 10 | 7 |
| Strombidium_oculatum | 143 | 9 | 5 |
| Chaetoceros_other | 267 | 9 | 5 |
| Laboea_strobila | 1,461 | 9 | 4 |
| G_delicatula_external_parasite | 424 | 9 | 3 |
| Strobilidium_morphotype1 | 242 | 8 | 7 |
| Emiliania_huxleyi | 140 | 8 | 2 |
| clusterflagellate | 283 | 7 | 5 |
| Didinium_sp | 0 | 7 | 3 |
| Strombidium_inclinatum | 216 | 6 | 4 |
| Ceratium | 778 | 6 | 4 |
| Chaetoceros_pennate | 964 | 6 | 2 |
| Cerataulina_flagellate | 137 | 5 | 1 |
| zooplankton | 58 | 5 | 5 |
| dino_large1 | 175 | 5 | 2 |
| Cochlodinium | 0 | 4 | 3 |
| Chaetoceros_flagellate | 145 | 4 | 2 |
| pollen | 0 | 4 | 4 |
| kiteflagellates | 521 | 4 | 2 |
| Stephanopyxis | 54 | 3 | 2 |
| Odontella | 83 | 3 | 3 |
| Euplotes_sp | 0 | 3 | 3 |
| Protoperidinium | 75 | 3 | 3 |
| Leegaardiella_ovalis | 242 | 3 | 3 |
| Strombidium_conicum | 85 | 2 | 2 |
| Lauderia | 294 | 1 | 1 |
| Chaetoceros_didymus_flagellate | 1,426 | 1 | 1 |
| Akashiwo | 0 | 1 | 1 |
| Strombidium_capitatum | 0 | 1 | 1 |
| G_delicatula_detritus | 0 | 1 | 1 |
| Gonyaulax | 564 | 0 | 0 |
| Strombidium_wulffi | 157 | 0 | 0 |

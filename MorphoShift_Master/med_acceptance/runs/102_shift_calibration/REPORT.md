# Run 102: source-fitted calibration and EM prior re-estimation at two outside sites

Exploratory diagnostic on frozen models. Rules were fixed in `AMENDMENT.md` before any score. Calibration maps were fitted on
Med development data with Med labels only. Outside-site labels were used only for scoring, except in the ORACLE rows, which
use the list of classes present at the site. The amendment calls them an upper bound; read them as a label-informed
sensitivity, not a method and not a bound, since at SYKE LIB-R4 is worse than raw on ECE and macro-F1 with them. The spent
reserved test, the sealed reserve and SYKE 2022 were not read. Gate: recomputed argmax and predictions equal the saved run 099 and run 100 predictions for
100% of rows, all 5 models, both sites.

## Verdict: W3 calibration FAILS (kill rule triggered)

| site | LIB-R4 ECE change, cal + EM per site vs raw [95% bin-clustered] | calibration only (secondary) |
|---|---|---|
| SYKE Utö 2021 (run 099) | +0.0347 [+0.0118, +0.0574] | +0.0441 [+0.0364, +0.0529] |
| WHOI 2014 (run 100) | +0.1515 [+0.1236, +0.1737] | +0.0475 [+0.0262, +0.0645] |

Positive means worse. For LIB-R4 the pipeline raises ECE at both sites, and calibration alone also raises it.

## Calibration fitted on Med development (day-grouped 5-fold NLL)

| model | raw NLL | TS | BCTS | VS | chosen | dev ECE raw → cal (in sample) | dev decisions changed |
|---|---|---|---|---|---|---|---|
| LIB_R4 | 0.2131 | 0.21594 | 0.17292 | 0.17838 | BCTS | 0.0067 → 0.0035 | 5.928% |
| LIB_R0 | 0.25403 | 0.25634 | 0.21224 | 0.21721 | BCTS | 0.0059 → 0.0056 | 6.772% |
| REF044 | 0.33821 | 0.34443 | 0.29231 | 0.29774 | BCTS | 0.0146 → 0.0088 | 8.054% |
| IMG090 | 0.10153 | 0.0861 | 0.09854 | 0.09216 | TS | 0.0137 → 0.0035 | 0.0% |
| IMG092 | 0.08687 | 0.07619 | 0.08084 | 0.08259 | TS | 0.0114 → 0.0043 | 0.0% |

On the source data the maps work as intended: NLL and ECE fall. The three morphometric-head models choose BCTS, whose per-class bias also changes some decisions; the two image models choose temperature scaling.

## SYKE Utö 2021 (run 099): 36,922 crops, 58 bins

True class shares (scoring only): Centric_diatoms 26.4%, Chaetoceros_spp 3.4%, Cryptophyceae 47.3%, Pyramimonas_spp 22.8%.

### Primary metric and calibration scores

Value (change from raw [95% bin-clustered, 2,000 draws]).

| model | condition | ECE-15 | NLL | Brier |
|---|---|---|---|---|
| LIB_R4 | raw | 0.2671 | 4.309 | 0.6570 |
| LIB_R4 | calibrated | 0.3112 (+0.0441 [+0.0364, +0.0529]) | 4.863 (+0.554 [+0.402, +0.696]) | 0.7377 (+0.0807 [+0.0642, +0.1006]) |
| LIB_R4 | cal + EM per site (primary) | 0.3017 (+0.0347 [+0.0118, +0.0574]) | 4.650 (+0.341 [+0.198, +0.480]) | 0.7159 (+0.0589 [+0.0194, +0.0985]) |
| LIB_R4 | cal + EM per bin | 0.3020 (+0.0349 [+0.0115, +0.0597]) | 4.837 (+0.528 [+0.160, +1.004]) | 0.6939 (+0.0369 [-0.0029, +0.0783]) |
| LIB_R4 | ORACLE: cal + EM, present classes only | 0.3308 (+0.0637 [+0.0251, +0.1011]) | 3.937 (-0.372 [-0.686, -0.070]) | 0.7526 (+0.0956 [+0.0375, +0.1526]) |
| LIB_R0 | raw | 0.2705 | 5.291 | 0.6626 |
| LIB_R0 | calibrated | 0.3123 (+0.0417 [+0.0354, +0.0490]) | 5.780 (+0.489 [+0.366, +0.621]) | 0.7412 (+0.0786 [+0.0640, +0.0961]) |
| LIB_R0 | cal + EM per site (primary) | 0.3063 (+0.0358 [+0.0182, +0.0530]) | 5.637 (+0.346 [+0.221, +0.468]) | 0.7254 (+0.0628 [+0.0296, +0.0962]) |
| LIB_R0 | cal + EM per bin | 0.3051 (+0.0345 [+0.0167, +0.0523]) | 5.814 (+0.523 [+0.175, +1.002]) | 0.7023 (+0.0398 [+0.0093, +0.0720]) |
| LIB_R0 | ORACLE: cal + EM, present classes only | 0.3373 (+0.0668 [+0.0329, +0.0994]) | 4.766 (-0.525 [-0.922, -0.116]) | 0.7659 (+0.1033 [+0.0520, +0.1535]) |
| REF044 | raw | 0.3033 | 4.847 | 0.7434 |
| REF044 | calibrated | 0.3741 (+0.0708 [+0.0575, +0.0860]) | 5.783 (+0.937 [+0.754, +1.110]) | 0.8639 (+0.1205 [+0.0942, +0.1502]) |
| REF044 | cal + EM per site (primary) | 0.3687 (+0.0654 [+0.0583, +0.0726]) | 5.383 (+0.536 [+0.415, +0.655]) | 0.8310 (+0.0875 [+0.0740, +0.1016]) |
| REF044 | cal + EM per bin | 0.3650 (+0.0617 [+0.0496, +0.0741]) | 5.697 (+0.850 [+0.412, +1.387]) | 0.8078 (+0.0644 [+0.0386, +0.0900]) |
| REF044 | ORACLE: cal + EM, present classes only | 0.3898 (+0.0866 [+0.0700, +0.1028]) | 4.396 (-0.450 [-0.945, +0.045]) | 0.8596 (+0.1161 [+0.0917, +0.1404]) |
| IMG090 | raw | 0.3356 | 2.234 | 0.7880 |
| IMG090 | calibrated | 0.2467 (-0.0889 [-0.0915, -0.0862]) | 1.562 (-0.672 [-0.829, -0.510]) | 0.7130 (-0.0750 [-0.0863, -0.0634]) |
| IMG090 | cal + EM per site (primary) | 0.2734 (-0.0622 [-0.0806, -0.0439]) | 1.418 (-0.816 [-1.026, -0.596]) | 0.7049 (-0.0831 [-0.1176, -0.0465]) |
| IMG090 | cal + EM per bin | 0.2820 (-0.0537 [-0.0939, -0.0064]) | 1.578 (-0.657 [-0.803, -0.502]) | 0.6869 (-0.1011 [-0.1624, -0.0307]) |
| IMG090 | ORACLE: cal + EM, present classes only | 0.1706 (-0.1650 [-0.2399, -0.0930]) | 0.969 (-1.265 [-1.775, -0.760]) | 0.5209 (-0.2670 [-0.4131, -0.1284]) |
| IMG092 | raw | 0.3474 | 2.506 | 0.7895 |
| IMG092 | calibrated | 0.2779 (-0.0695 [-0.0732, -0.0656]) | 1.767 (-0.740 [-0.959, -0.529]) | 0.7221 (-0.0674 [-0.0783, -0.0566]) |
| IMG092 | cal + EM per site (primary) | 0.3801 (+0.0327 [+0.0138, +0.0538]) | 2.062 (-0.445 [-0.711, -0.176]) | 0.8498 (+0.0603 [+0.0240, +0.0988]) |
| IMG092 | cal + EM per bin | 0.3759 (+0.0285 [+0.0037, +0.0525]) | 2.165 (-0.342 [-0.547, -0.150]) | 0.8224 (+0.0329 [-0.0065, +0.0718]) |
| IMG092 | ORACLE: cal + EM, present classes only | 0.2744 (-0.0730 [-0.1459, -0.0019]) | 1.420 (-1.086 [-1.750, -0.434]) | 0.6741 (-0.1154 [-0.2426, +0.0088]) |

### Classification and abundance (percentage points)

| model | condition | macro-F1 | accuracy | balanced accuracy | Bray-Curtis (posterior) | Bray-Curtis (count) | decisions changed |
|---|---|---|---|---|---|---|---|
| LIB_R4 | raw | 57.25 | 58.69 | 54.33 | 29.07 | 27.77 | – |
| LIB_R4 | calibrated | 54.48 (-2.77 [-3.56, -1.99]) | 54.53 (-4.15 [-5.68, -2.82]) | 54.33 (+0.00 [-0.47, +0.69]) | 33.30 (+4.23 [+2.88, +5.64]) | 31.98 (+4.20 [+2.84, +5.63]) | 11.55% |
| LIB_R4 | cal + EM per site (primary) | 55.68 (-1.57 [-3.72, +0.37]) | 57.26 (-1.42 [-3.47, +0.58]) | 53.13 (-1.20 [-2.22, -0.08]) | 32.94 (+3.87 [+1.71, +5.98]) | 30.85 (+3.08 [+0.85, +5.22]) | 22.1% |
| LIB_R4 | cal + EM per bin | 58.78 (+1.53 [-0.29, +3.24]) | 59.04 (+0.35 [-1.45, +2.20]) | 56.11 (+1.78 [+0.86, +2.72]) | 28.51 (-0.56 [-2.56, +1.50]) | 27.56 (-0.21 [-2.21, +1.94]) | 21.26% |
| LIB_R4 | ORACLE: cal + EM, present classes only | 46.94 (-10.31 [-12.04, -8.19]) | 57.67 (-1.02 [-3.03, +0.98]) | 55.43 (+1.10 [-0.07, +2.30]) | 30.93 (+1.86 [-0.27, +4.00]) | 28.89 (+1.12 [-0.99, +3.32]) | 36.55% |
| LIB_R0 | raw | 56.24 | 58.74 | 53.58 | 29.23 | 28.10 | – |
| LIB_R0 | calibrated | 53.67 (-2.57 [-3.22, -1.94]) | 54.57 (-4.17 [-5.55, -2.98]) | 53.10 (-0.48 [-1.01, +0.22]) | 33.04 (+3.80 [+2.44, +5.08]) | 31.66 (+3.56 [+2.11, +4.89]) | 11.37% |
| LIB_R0 | cal + EM per site (primary) | 53.78 (-2.46 [-4.56, -0.50]) | 56.43 (-2.32 [-4.24, -0.49]) | 52.53 (-1.05 [-2.04, +0.20]) | 34.22 (+4.98 [+2.90, +6.98]) | 32.43 (+4.33 [+2.24, +6.35]) | 22.86% |
| LIB_R0 | cal + EM per bin | 56.75 (+0.51 [-1.16, +2.16]) | 58.47 (-0.27 [-1.87, +1.32]) | 55.12 (+1.55 [+0.49, +2.76]) | 29.18 (-0.05 [-2.01, +1.95]) | 28.08 (-0.02 [-2.00, +2.08]) | 21.34% |
| LIB_R0 | ORACLE: cal + EM, present classes only | 45.85 (-10.39 [-12.31, -7.90]) | 56.78 (-1.96 [-3.85, -0.15]) | 54.81 (+1.23 [+0.05, +2.56]) | 32.43 (+3.20 [+1.10, +5.28]) | 30.60 (+2.50 [+0.43, +4.56]) | 37.27% |
| REF044 | raw | 54.43 | 54.56 | 51.09 | 34.37 | 32.54 | – |
| REF044 | calibrated | 51.37 (-3.07 [-3.94, -2.21]) | 49.01 (-5.54 [-7.56, -3.70]) | 48.32 (-2.78 [-3.43, -1.96]) | 38.97 (+4.60 [+2.75, +6.36]) | 37.62 (+5.07 [+3.13, +6.94]) | 12.23% |
| REF044 | cal + EM per site (primary) | 52.69 (-1.74 [-3.45, -0.09]) | 51.97 (-2.59 [-3.56, -1.78]) | 47.20 (-3.89 [-4.47, -2.78]) | 36.10 (+1.73 [+0.78, +2.66]) | 34.95 (+2.40 [+1.41, +3.37]) | 12.6% |
| REF044 | cal + EM per bin | 55.59 (+1.16 [-0.64, +2.75]) | 53.59 (-0.96 [-2.19, +0.09]) | 50.12 (-0.97 [-1.89, +0.05]) | 33.29 (-1.07 [-2.56, +0.39]) | 32.74 (+0.20 [-1.20, +1.57]) | 13.8% |
| REF044 | ORACLE: cal + EM, present classes only | 44.76 (-9.67 [-11.09, -7.86]) | 52.19 (-2.37 [-3.47, -1.46]) | 50.11 (-0.98 [-1.61, +0.00]) | 34.51 (+0.15 [-1.40, +1.53]) | 33.29 (+0.75 [-0.85, +2.20]) | 29.06% |
| IMG090 | raw | 57.19 | 51.58 | 57.73 | 37.81 | 36.39 | – |
| IMG090 | calibrated | 57.19 (+0.00 [+0.00, +0.00]) | 51.58 (+0.00 [+0.00, +0.00]) | 57.73 (+0.00 [+0.00, +0.00]) | 39.93 (+2.12 [+1.63, +2.61]) | 36.39 (+0.00 [+0.00, +0.00]) | 0.0% |
| IMG090 | cal + EM per site (primary) | 56.88 (-0.30 [-4.10, +3.12]) | 52.56 (+0.97 [-1.49, +3.30]) | 53.42 (-4.31 [-6.39, -2.29]) | 40.05 (+2.24 [-0.39, +4.70]) | 38.59 (+2.20 [-0.57, +4.82]) | 26.14% |
| IMG090 | cal + EM per bin | 62.04 (+4.86 [+2.41, +7.17]) | 56.25 (+4.67 [+1.32, +7.91]) | 59.16 (+1.44 [-0.75, +3.84]) | 30.40 (-7.41 [-9.98, -4.77]) | 28.87 (-7.52 [-10.35, -4.56]) | 29.09% |
| IMG090 | ORACLE: cal + EM, present classes only | 62.59 (+5.41 [+0.56, +9.21]) | 63.59 (+12.01 [+3.15, +21.23]) | 65.36 (+7.63 [+4.24, +10.29]) | 34.71 (-3.10 [-7.84, +1.11]) | 33.31 (-3.08 [-8.01, +1.32]) | 32.94% |
| IMG092 | raw | 54.82 | 52.25 | 60.53 | 39.40 | 38.36 | – |
| IMG092 | calibrated | 54.82 (+0.00 [+0.00, +0.00]) | 52.25 (+0.00 [+0.00, +0.00]) | 60.53 (+0.00 [+0.00, +0.00]) | 40.67 (+1.27 [+1.04, +1.50]) | 38.36 (+0.00 [+0.00, +0.00]) | 0.0% |
| IMG092 | cal + EM per site (primary) | 52.11 (-2.71 [-5.50, -0.09]) | 47.58 (-4.67 [-7.08, -2.41]) | 53.93 (-6.60 [-8.34, -4.93]) | 48.15 (+8.75 [+6.63, +10.73]) | 48.50 (+10.14 [+7.95, +12.32]) | 29.23% |
| IMG092 | cal + EM per bin | 56.28 (+1.46 [-0.34, +3.07]) | 50.65 (-1.60 [-3.45, +0.30]) | 58.93 (-1.60 [-3.15, -0.01]) | 41.78 (+2.38 [+0.36, +4.30]) | 41.83 (+3.46 [+1.29, +5.55]) | 27.74% |
| IMG092 | ORACLE: cal + EM, present classes only | 53.75 (-1.07 [-3.75, +1.16]) | 56.49 (+4.24 [-2.49, +11.02]) | 63.55 (+3.02 [+0.49, +4.87]) | 42.19 (+2.79 [-1.10, +6.38]) | 41.88 (+3.52 [-0.86, +7.50]) | 35.83% |

### Label-shift diagnostic before EM

| model | TV(BBSE, EM) | NNLS residual | flag | largest EM class | TV(dev prior, true)* | TV(EM prior, true)* | EM iterations site / bin max |
|---|---|---|---|---|---|---|---|
| LIB_R4 | 0.075 | 0.0197 | plausible | Pyramimonas_spp 33% | 0.8409 | 0.3025 | 18 / 421 |
| LIB_R0 | 0.0784 | 0.02 | plausible | Pyramimonas_spp 35% | 0.8409 | 0.3278 | 20 / 663 |
| REF044 | 0.0301 | 0.0446 | plausible | Cryptophyceae 30% | 0.8409 | 0.1995 | 68 / 746 |
| IMG090 | 0.1756 | 0.0048 | implausible | Pyramimonas_spp 34% | 0.8409 | 0.2603 | 56 / 851 |
| IMG092 | 0.1959 | 0.0096 | implausible | Pyramimonas_spp 50% | 0.8409 | 0.4305 | 69 / 229 |

\* uses target labels, for scoring only.

### Predicted (q), BBSE and EM class priors

Classes reaching 1% in q, BBSE or EM; all 15 are in `metrics.json`.

| model | class | q | BBSE | EM | true (scoring only) |
|---|---|---|---|---|---|
| LIB_R4 | Centric_diatoms | 0.186 | 0.1684 | 0.1322 | 0.2643 |
| LIB_R4 | Chaetoceros_spp | 0.0568 | 0.0578 | 0.0285 | 0.0342 |
| LIB_R4 | Cryptophyceae | 0.3202 | 0.3073 | 0.3087 | 0.4733 |
| LIB_R4 | Leptocylindrus_spp | 0.1318 | 0.132 | 0.1343 | 0 |
| LIB_R4 | Prorocentrum_redfieldii | 0.032 | 0.0206 | 0.0124 | 0 |
| LIB_R4 | Pyramimonas_spp | 0.2302 | 0.273 | 0.3298 | 0.2281 |
| LIB_R4 | Tenuicylindrus_belgicus | 0.0396 | 0.0394 | 0.054 | 0 |
| LIB_R0 | Centric_diatoms | 0.1778 | 0.1479 | 0.1153 | 0.2643 |
| LIB_R0 | Chaetoceros_spp | 0.0545 | 0.0506 | 0.0306 | 0.0342 |
| LIB_R0 | Cryptophyceae | 0.3197 | 0.3034 | 0.2981 | 0.4733 |
| LIB_R0 | Leptocylindrus_spp | 0.123 | 0.1242 | 0.1169 | 0 |
| LIB_R0 | Prorocentrum_redfieldii | 0.0303 | 0.0232 | 0.0107 | 0 |
| LIB_R0 | Pyramimonas_spp | 0.2371 | 0.2965 | 0.3537 | 0.2281 |
| LIB_R0 | Tenuicylindrus_belgicus | 0.0538 | 0.0532 | 0.0744 | 0 |
| REF044 | Centric_diatoms | 0.2788 | 0.2534 | 0.2508 | 0.2643 |
| REF044 | Chaetoceros_spp | 0.0486 | 0.0369 | 0.0239 | 0.0342 |
| REF044 | Cryptophyceae | 0.3037 | 0.2791 | 0.2977 | 0.4733 |
| REF044 | Leptocylindrus_spp | 0.151 | 0.1518 | 0.1565 | 0 |
| REF044 | Prorocentrum_redfieldii | 0.0198 | 0.0127 | 0.0014 | 0 |
| REF044 | Pyramimonas_spp | 0.1636 | 0.2348 | 0.2316 | 0.2281 |
| REF044 | Tenuicylindrus_belgicus | 0.0321 | 0.0312 | 0.0379 | 0 |
| IMG090 | Centric_diatoms | 0.3146 | 0.3006 | 0.2731 | 0.2643 |
| IMG090 | Chaetoceros_spp | 0.0584 | 0.0552 | 0.0223 | 0.0342 |
| IMG090 | Cryptophyceae | 0.2816 | 0.2765 | 0.2249 | 0.4733 |
| IMG090 | Leptocylindrus_spp | 0.0424 | 0.0427 | 0.0035 | 0 |
| IMG090 | Prorocentrum_redfieldii | 0.0178 | 0.016 | 0.0 | 0 |
| IMG090 | Pyramimonas_spp | 0.1718 | 0.1992 | 0.3353 | 0.2281 |
| IMG090 | Tenuicylindrus_belgicus | 0.1008 | 0.1014 | 0.1409 | 0 |
| IMG092 | Centric_diatoms | 0.1964 | 0.1715 | 0.1353 | 0.2643 |
| IMG092 | Chaetoceros_spp | 0.072 | 0.0739 | 0.0329 | 0.0342 |
| IMG092 | Cryptophyceae | 0.2481 | 0.2384 | 0.1732 | 0.4733 |
| IMG092 | Leptocylindrus_spp | 0.0404 | 0.0405 | 0.0082 | 0 |
| IMG092 | Prorocentrum_redfieldii | 0.0155 | 0.0149 | 0.0 | 0 |
| IMG092 | Pyramimonas_spp | 0.3114 | 0.3534 | 0.501 | 0.2281 |
| IMG092 | Tenuicylindrus_belgicus | 0.1011 | 0.1006 | 0.1486 | 0 |

## WHOI 2014 (run 100): 8,647 crops, 71 bins

True class shares (scoring only): Asterionellopsis_cf._glacialis 1.5%, Chaetoceros_spp 21.6%, Leptocylindrus_spp 49.1%, Proboscia_spp._Rhizosolenia_spp 25.4%, Prorocentrum_redfieldii 1.9%, Thalassionema_spp 0.4%.

### Primary metric and calibration scores

Value (change from raw [95% bin-clustered, 2,000 draws]).

| model | condition | ECE-15 | NLL | Brier |
|---|---|---|---|---|
| LIB_R4 | raw | 0.5027 | 2.741 | 1.1193 |
| LIB_R4 | calibrated | 0.5502 (+0.0475 [+0.0262, +0.0645]) | 3.264 (+0.522 [+0.379, +0.633]) | 1.1914 (+0.0721 [+0.0356, +0.0995]) |
| LIB_R4 | cal + EM per site (primary) | 0.6541 (+0.1515 [+0.1236, +0.1737]) | 4.950 (+2.208 [+1.885, +2.473]) | 1.3826 (+0.2633 [+0.2175, +0.2982]) |
| LIB_R4 | cal + EM per bin | 0.6686 (+0.1659 [+0.1365, +0.1889]) | 6.488 (+3.747 [+2.873, +4.779]) | 1.3868 (+0.2676 [+0.2114, +0.3111]) |
| LIB_R4 | ORACLE: cal + EM, present classes only | 0.0877 (-0.4150 [-0.4679, -0.3609]) | 0.608 (-2.133 [-2.364, -1.892]) | 0.3181 (-0.8012 [-0.8907, -0.7092]) |
| LIB_R0 | raw | 0.5264 | 2.891 | 1.1588 |
| LIB_R0 | calibrated | 0.5403 (+0.0139 [-0.0022, +0.0266]) | 3.238 (+0.347 [+0.226, +0.443]) | 1.1813 (+0.0225 [-0.0054, +0.0439]) |
| LIB_R0 | cal + EM per site (primary) | 0.6424 (+0.1160 [+0.0973, +0.1321]) | 5.059 (+2.168 [+1.805, +2.468]) | 1.3516 (+0.1928 [+0.1610, +0.2216]) |
| LIB_R0 | cal + EM per bin | 0.6581 (+0.1317 [+0.1100, +0.1495]) | 6.875 (+3.984 [+3.103, +5.046]) | 1.3590 (+0.2002 [+0.1599, +0.2351]) |
| LIB_R0 | ORACLE: cal + EM, present classes only | 0.0665 (-0.4599 [-0.5155, -0.3977]) | 0.574 (-2.317 [-2.600, -2.016]) | 0.3041 (-0.8547 [-0.9458, -0.7550]) |
| REF044 | raw | 0.5116 | 2.497 | 1.1544 |
| REF044 | calibrated | 0.5478 (+0.0362 [+0.0169, +0.0523]) | 2.931 (+0.434 [+0.327, +0.519]) | 1.2024 (+0.0480 [+0.0150, +0.0742]) |
| REF044 | cal + EM per site (primary) | 0.6983 (+0.1866 [+0.1639, +0.2088]) | 4.805 (+2.308 [+2.077, +2.512]) | 1.4617 (+0.3073 [+0.2642, +0.3436]) |
| REF044 | cal + EM per bin | 0.7097 (+0.1980 [+0.1740, +0.2205]) | 7.509 (+5.012 [+3.682, +6.907]) | 1.4716 (+0.3172 [+0.2695, +0.3584]) |
| REF044 | ORACLE: cal + EM, present classes only | 0.1462 (-0.3654 [-0.4438, -0.2896]) | 0.840 (-1.657 [-1.915, -1.408]) | 0.3970 (-0.7574 [-0.8787, -0.6389]) |
| IMG090 | raw | 0.6874 | 8.642 | 1.4179 |
| IMG090 | calibrated | 0.6454 (-0.0420 [-0.0475, -0.0374]) | 5.374 (-3.267 [-3.634, -2.821]) | 1.3651 (-0.0528 [-0.0589, -0.0466]) |
| IMG090 | cal + EM per site (primary) | 0.7733 (+0.0859 [+0.0713, +0.1007]) | 8.415 (-0.227 [-0.393, -0.030]) | 1.5848 (+0.1669 [+0.1411, +0.1952]) |
| IMG090 | cal + EM per bin | 0.7729 (+0.0855 [+0.0688, +0.1018]) | 10.996 (+2.354 [+1.264, +3.618]) | 1.5792 (+0.1612 [+0.1319, +0.1899]) |
| IMG090 | ORACLE: cal + EM, present classes only | 0.1190 (-0.5684 [-0.6297, -0.4886]) | 0.785 (-7.856 [-8.769, -6.732]) | 0.3799 (-1.0380 [-1.1405, -0.9074]) |
| IMG092 | raw | 0.6830 | 9.150 | 1.3989 |
| IMG092 | calibrated | 0.6488 (-0.0343 [-0.0380, -0.0307]) | 5.943 (-3.207 [-3.603, -2.753]) | 1.3546 (-0.0443 [-0.0497, -0.0389]) |
| IMG092 | cal + EM per site (primary) | 0.7670 (+0.0840 [+0.0706, +0.0990]) | 8.763 (-0.387 [-0.568, -0.180]) | 1.5603 (+0.1614 [+0.1362, +0.1886]) |
| IMG092 | cal + EM per bin | 0.7605 (+0.0775 [+0.0622, +0.0929]) | 11.116 (+1.966 [+0.935, +3.124]) | 1.5458 (+0.1469 [+0.1194, +0.1738]) |
| IMG092 | ORACLE: cal + EM, present classes only | 0.2464 (-0.4366 [-0.4834, -0.3793]) | 1.454 (-7.695 [-8.632, -6.597]) | 0.5794 (-0.8195 [-0.9043, -0.7155]) |

### Classification and abundance (percentage points)

| model | condition | macro-F1 | accuracy | balanced accuracy | Bray-Curtis (posterior) | Bray-Curtis (count) | decisions changed |
|---|---|---|---|---|---|---|---|
| LIB_R4 | raw | 53.89 | 32.12 | 42.80 | 56.72 | 56.79 | – |
| LIB_R4 | calibrated | 53.20 (-0.69 [-2.65, +1.47]) | 30.33 (-1.78 [-3.35, +0.11]) | 41.16 (-1.64 [-3.93, +0.64]) | 55.11 (-1.61 [-3.12, -0.17]) | 54.78 (-2.01 [-4.16, -0.17]) | 11.91% |
| LIB_R4 | cal + EM per site (primary) | 46.67 (-7.22 [-9.43, -4.76]) | 24.41 (-7.70 [-9.36, -5.87]) | 32.72 (-10.07 [-12.47, -7.80]) | 64.42 (+7.70 [+5.90, +9.44]) | 64.59 (+7.81 [+4.81, +10.62]) | 20.03% |
| LIB_R4 | cal + EM per bin | 49.19 (-4.70 [-7.81, -1.59]) | 25.70 (-6.42 [-8.20, -4.24]) | 35.56 (-7.24 [-10.02, -4.59]) | 62.58 (+5.86 [+3.65, +7.90]) | 63.23 (+6.45 [+3.94, +8.88]) | 20.02% |
| LIB_R4 | ORACLE: cal + EM, present classes only | 69.38 (+15.49 [+11.88, +19.05]) | 78.42 (+46.31 [+41.22, +51.29]) | 61.99 (+19.19 [+15.09, +23.07]) | 18.53 (-38.18 [-42.79, -34.01]) | 17.52 (-39.26 [-44.41, -34.42]) | 63.46% |
| LIB_R0 | raw | 51.60 | 31.59 | 44.18 | 56.07 | 55.88 | – |
| LIB_R0 | calibrated | 53.39 (+1.78 [-0.01, +3.81]) | 32.09 (+0.50 [-0.74, +2.05]) | 44.14 (-0.04 [-1.74, +1.72]) | 53.68 (-2.39 [-3.56, -1.31]) | 53.69 (-2.19 [-3.74, -0.61]) | 8.89% |
| LIB_R0 | cal + EM per site (primary) | 45.88 (-5.73 [-8.25, -2.72]) | 26.46 (-5.13 [-6.34, -3.88]) | 33.54 (-10.64 [-12.81, -8.12]) | 62.08 (+6.02 [+4.43, +7.61]) | 62.81 (+6.93 [+4.49, +9.69]) | 18.09% |
| LIB_R0 | cal + EM per bin | 48.31 (-3.30 [-6.00, -0.17]) | 27.60 (-3.99 [-5.42, -2.30]) | 36.43 (-7.75 [-9.90, -4.98]) | 60.41 (+4.34 [+2.43, +6.23]) | 61.10 (+5.22 [+2.56, +8.12]) | 17.14% |
| LIB_R0 | ORACLE: cal + EM, present classes only | 65.88 (+14.28 [+10.57, +17.85]) | 79.33 (+47.74 [+43.06, +52.05]) | 59.56 (+15.38 [+12.03, +18.87]) | 16.87 (-39.20 [-43.63, -34.74]) | 15.42 (-40.46 [-45.88, -35.09]) | 63.63% |
| REF044 | raw | 41.70 | 26.22 | 31.36 | 62.13 | 64.81 | – |
| REF044 | calibrated | 40.10 (-1.60 [-3.61, +0.65]) | 26.74 (+0.52 [-1.18, +2.51]) | 29.01 (-2.35 [-4.46, -0.53]) | 58.65 (-3.48 [-5.31, -1.90]) | 59.45 (-5.37 [-8.42, -2.76]) | 11.83% |
| REF044 | cal + EM per site (primary) | 24.66 (-17.04 [-20.34, -13.83]) | 17.60 (-8.62 [-10.37, -6.79]) | 15.81 (-15.55 [-19.45, -12.49]) | 71.02 (+8.89 [+7.00, +10.89]) | 72.75 (+7.93 [+5.17, +10.65]) | 20.39% |
| REF044 | cal + EM per bin | 33.54 (-8.16 [-11.39, -4.85]) | 19.57 (-6.65 [-8.63, -4.50]) | 22.12 (-9.24 [-11.57, -7.15]) | 70.29 (+8.16 [+5.61, +10.65]) | 70.71 (+5.90 [+3.49, +8.55]) | 21.06% |
| REF044 | ORACLE: cal + EM, present classes only | 45.18 (+3.48 [-1.03, +7.59]) | 73.84 (+47.62 [+40.75, +54.70]) | 42.36 (+11.00 [+6.27, +14.83]) | 23.45 (-38.68 [-43.87, -33.47]) | 24.63 (-40.18 [-46.17, -34.36]) | 71.39% |
| IMG090 | raw | 53.17 | 24.74 | 42.75 | 63.69 | 64.04 | – |
| IMG090 | calibrated | 53.17 (+0.00 [+0.00, +0.00]) | 24.74 (+0.00 [+0.00, +0.00]) | 42.75 (+0.00 [+0.00, +0.00]) | 63.90 (+0.21 [-0.13, +0.52]) | 64.04 (+0.00 [+0.00, +0.00]) | 0.0% |
| IMG090 | cal + EM per site (primary) | 44.17 (-9.00 [-11.02, -6.89]) | 16.28 (-8.45 [-10.24, -6.92]) | 32.35 (-10.41 [-12.83, -8.44]) | 76.52 (+12.83 [+10.86, +14.85]) | 76.99 (+12.95 [+10.63, +15.47]) | 15.25% |
| IMG090 | cal + EM per bin | 45.81 (-7.37 [-9.70, -4.94]) | 17.34 (-7.40 [-8.94, -5.94]) | 33.16 (-9.60 [-11.72, -7.80]) | 74.29 (+10.61 [+8.51, +12.79]) | 74.39 (+10.35 [+8.27, +12.50]) | 13.47% |
| IMG090 | ORACLE: cal + EM, present classes only | 74.13 (+20.95 [+16.85, +24.54]) | 75.03 (+50.29 [+44.17, +55.11]) | 75.96 (+33.21 [+29.66, +36.13]) | 18.19 (-45.50 [-49.52, -41.33]) | 17.23 (-46.80 [-51.44, -42.19]) | 73.39% |
| IMG092 | raw | 55.06 | 26.00 | 43.83 | 61.86 | 61.84 | – |
| IMG092 | calibrated | 55.06 (+0.00 [+0.00, +0.00]) | 26.00 (+0.00 [+0.00, +0.00]) | 43.83 (+0.00 [+0.00, +0.00]) | 62.06 (+0.20 [-0.04, +0.45]) | 61.84 (+0.00 [+0.00, +0.00]) | 0.0% |
| IMG092 | cal + EM per site (primary) | 44.82 (-10.23 [-12.63, -7.81]) | 17.69 (-8.30 [-10.17, -6.74]) | 32.19 (-11.64 [-14.61, -8.86]) | 74.09 (+12.23 [+10.20, +14.38]) | 74.87 (+13.03 [+10.64, +15.54]) | 13.45% |
| IMG092 | cal + EM per bin | 47.58 (-7.48 [-9.82, -5.15]) | 19.28 (-6.72 [-8.11, -5.37]) | 34.24 (-9.59 [-12.07, -7.39]) | 71.70 (+9.84 [+7.56, +12.27]) | 71.89 (+10.05 [+7.65, +12.59]) | 11.77% |
| IMG092 | ORACLE: cal + EM, present classes only | 68.99 (+13.93 [+9.60, +17.92]) | 64.31 (+38.31 [+33.02, +42.81]) | 72.57 (+28.73 [+24.96, +31.98]) | 24.60 (-37.26 [-41.18, -33.44]) | 24.48 (-37.36 [-41.31, -33.40]) | 72.61% |

### Label-shift diagnostic before EM

| model | TV(BBSE, EM) | NNLS residual | flag | largest EM class | TV(dev prior, true)* | TV(EM prior, true)* | EM iterations site / bin max |
|---|---|---|---|---|---|---|---|
| LIB_R4 | 0.0909 | 0.002 | plausible | Tenuicylindrus_belgicus 53% | 0.5925 | 0.7 | 23 / 682 |
| LIB_R0 | 0.0814 | 0.0036 | plausible | Tenuicylindrus_belgicus 51% | 0.5925 | 0.6832 | 30 / 1000 |
| REF044 | 0.0991 | 0.0036 | plausible | Tenuicylindrus_belgicus 56% | 0.5925 | 0.7393 | 51 / 1000 |
| IMG090 | 0.117 | 0.0015 | implausible | Tenuicylindrus_belgicus 74% | 0.5925 | 0.824 | 80 / 655 |
| IMG092 | 0.1072 | 0.0088 | implausible | Tenuicylindrus_belgicus 66% | 0.5925 | 0.8048 | 35 / 913 |

\* uses target labels, for scoring only.

### Predicted (q), BBSE and EM class priors

Classes reaching 1% in q, BBSE or EM; all 15 are in `metrics.json`.

| model | class | q | BBSE | EM | true (scoring only) |
|---|---|---|---|---|---|
| LIB_R4 | Asterionellopsis_cf._glacialis | 0.0131 | 0.0121 | 0.0054 | 0.0148 |
| LIB_R4 | Centric_diatoms | 0.0116 | 0.0041 | 0.0048 | 0 |
| LIB_R4 | Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | 0.0198 | 0.0287 | 0.041 | 0 |
| LIB_R4 | Chaetoceros_spp | 0.1028 | 0.0938 | 0.0698 | 0.2164 |
| LIB_R4 | Cryptophyceae | 0.0259 | 0.023 | 0.0143 | 0 |
| LIB_R4 | Hemiaulus_hauckii_Hemiaulus_sinensis | 0.0141 | 0.0136 | 0.0102 | 0 |
| LIB_R4 | Leptocylindrus_spp | 0.1419 | 0.1363 | 0.0927 | 0.491 |
| LIB_R4 | Proboscia_spp._Rhizosolenia_spp | 0.1249 | 0.1239 | 0.1219 | 0.2543 |
| LIB_R4 | Pyramimonas_spp | 0.0716 | 0.0864 | 0.1 | 0 |
| LIB_R4 | Tenuicylindrus_belgicus | 0.4591 | 0.4682 | 0.5285 | 0 |
| LIB_R0 | Asterionellopsis_cf._glacialis | 0.0192 | 0.0165 | 0.0062 | 0.0148 |
| LIB_R0 | Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | 0.0157 | 0.0248 | 0.0387 | 0 |
| LIB_R0 | Chaetoceros_spp | 0.0956 | 0.0875 | 0.0738 | 0.2164 |
| LIB_R0 | Cryptophyceae | 0.0271 | 0.0233 | 0.0155 | 0 |
| LIB_R0 | Hemiaulus_hauckii_Hemiaulus_sinensis | 0.0165 | 0.016 | 0.0116 | 0 |
| LIB_R0 | Leptocylindrus_spp | 0.108 | 0.0982 | 0.0613 | 0.491 |
| LIB_R0 | Proboscia_spp._Rhizosolenia_spp | 0.1642 | 0.1696 | 0.1656 | 0.2543 |
| LIB_R0 | Prorocentrum_redfieldii | 0.011 | 0.0092 | 0.0083 | 0.0194 |
| LIB_R0 | Pyramimonas_spp | 0.0701 | 0.0888 | 0.098 | 0 |
| LIB_R0 | Tenuicylindrus_belgicus | 0.457 | 0.4603 | 0.5149 | 0 |
| REF044 | Asterionellopsis_cf._glacialis | 0.012 | 0.004 | 0.0 | 0.0148 |
| REF044 | Centric_diatoms | 0.0253 | 0.0204 | 0.0182 | 0 |
| REF044 | Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | 0.0243 | 0.0495 | 0.0571 | 0 |
| REF044 | Chaetoceros_spp | 0.1184 | 0.0994 | 0.0742 | 0.2164 |
| REF044 | Cryptophyceae | 0.0398 | 0.0372 | 0.0351 | 0 |
| REF044 | Hemiaulus_hauckii_Hemiaulus_sinensis | 0.0146 | 0.0131 | 0.0094 | 0 |
| REF044 | Leptocylindrus_spp | 0.1643 | 0.1617 | 0.1089 | 0.491 |
| REF044 | Proboscia_spp._Rhizosolenia_spp | 0.086 | 0.0799 | 0.0755 | 0.2543 |
| REF044 | Pyramimonas_spp | 0.0276 | 0.0409 | 0.0602 | 0 |
| REF044 | Tenuicylindrus_belgicus | 0.4759 | 0.4863 | 0.5573 | 0 |
| IMG090 | Chaetoceros_spp | 0.1372 | 0.1412 | 0.0931 | 0.2164 |
| IMG090 | Hemiaulus_hauckii_Hemiaulus_sinensis | 0.0132 | 0.013 | 0.0054 | 0 |
| IMG090 | Leptocylindrus_spp | 0.0576 | 0.058 | 0.0298 | 0.491 |
| IMG090 | Proboscia_spp._Rhizosolenia_spp | 0.0607 | 0.0533 | 0.0375 | 0.2543 |
| IMG090 | Prorocentrum_redfieldii | 0.0109 | 0.0104 | 0.0087 | 0.0194 |
| IMG090 | Pyramimonas_spp | 0.0419 | 0.05 | 0.0728 | 0 |
| IMG090 | Tenuicylindrus_belgicus | 0.64 | 0.6461 | 0.7384 | 0 |
| IMG092 | Chaetoceros_spp | 0.1353 | 0.1405 | 0.0951 | 0.2164 |
| IMG092 | Hemiaulus_hauckii_Hemiaulus_sinensis | 0.0142 | 0.014 | 0.0091 | 0 |
| IMG092 | Leptocylindrus_spp | 0.0544 | 0.0531 | 0.033 | 0.491 |
| IMG092 | Proboscia_spp._Rhizosolenia_spp | 0.0769 | 0.0755 | 0.0519 | 0.2543 |
| IMG092 | Prorocentrum_redfieldii | 0.0109 | 0.0108 | 0.0068 | 0.0194 |
| IMG092 | Pyramimonas_spp | 0.0818 | 0.0928 | 0.1274 | 0 |
| IMG092 | Tenuicylindrus_belgicus | 0.5942 | 0.592 | 0.6636 | 0 |

## Reading

- **EM per site does not rescue calibration.** For LIB-R4 it worsens ECE at both sites, macro-F1 falls at WHOI
  (53.9 → 46.7) and abundance error rises at both sites
  (SYKE 29.1 → 32.9, WHOI
  56.7 → 64.4).
- **At WHOI the label-shift assumption does not hold.** The class mix does differ from development, but that is not the
  only change. LIB-R4 puts 53% of the estimated prior on
  Tenuicylindrus_belgicus, which has no scored crops there. EM reinforces that confusion. The estimated prior ends further from the
  truth (TV 0.7) than the development prior
  (0.5925).
- **The BBSE guard did not catch it.** It flags label shift as plausible for LIB-R4 at both sites. BBSE and EM start from the
  same shifted probabilities, so their agreement does not show that the label-shift assumption holds. The flag should not be
  used as a safety check here.
- **SYKE:** the EM prior is closer to the truth than the development prior (TV 0.3025
  against 0.8409), yet ECE and abundance error are still worse than raw.
- **Per-bin EM** is better than per-site EM on macro-F1 for all five models at both sites, but for LIB-R4 it does not lower ECE at either
  site. It is secondary, and some WHOI bins stop at the 1,000-iteration cap for some models.
- **Image models:** temperature scaling alone lowers their ECE at both sites without changing decisions. Their ECE stays
  high. This is descriptive and does not change the LIB-R4 verdict.
- **ORACLE (label-informed sensitivity):** restricting to the classes present improves WHOI strongly (LIB-R4 ECE 0.503 →
  0.088, accuracy 32.1 → 78.4),
  so much of the WHOI error goes to classes that are not there. At SYKE it is worse than raw for LIB-R4 on ECE
  (0.267 → 0.331) and macro-F1 (57.3 → 46.9). It needs knowledge a new site would have
  to supply from a local class list, and this run does not test that.

## Limits

- Two sites, one source development set of 13 days, selected maps with one grouped CV. Exploratory.
- Intervals cover bin sampling only, not the choice of site or the fitted maps.

## Deviations

- Library values were recomputed on 5 December after the 4 December out-of-memory stop. The partly finished WHOI work had not
  been written to disk, so both sites were computed from the start, with 3 workers instead of 6, one BLAS thread each, and
  each chunk saved. The run's own `libworker.py` was used unchanged, with 0 failures, and the 100% prediction gate passed.

- `run.py` was rerun on 5 December with one output change: q, BBSE and EM priors are saved for all 15 classes instead of
  the largest 8. The scores are unchanged.

## Files

`AMENDMENT.md`, `run.py`, `libcache.py`, `make_report.py`, `metrics.json`, `run_log.txt`, `work/`.

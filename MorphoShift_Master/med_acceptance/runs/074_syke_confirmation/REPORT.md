# Frozen cross-site comparison on Finnish IFCB images

**Mixed training passed the prespecified transfer gate for two groups.** Relative to the equal-budget Med-only head, it gained **3.31 macro-F1 points** (paired acquisition-day 95% interval **+1.10 to +5.54**). All heads kept the original five output groups. This is two-group evidence on Finnish IFCB images. It leaves the other three groups, different instrument families, and unknown-taxon rejection untested. [Protocol](DESIGN.md) · [Metrics and per-group results](metrics.json)

| Inputs | Med only | Med + earlier WHOI | Difference and paired 95% interval |
|---|---:|---:|---:|
| 23 named concepts | 91.24% | 94.56% | +3.31 points (+1.10 to +5.54) |
| Image embeddings and crop dimensions | 95.50% | 97.63% | +2.13 points (−1.19 to +4.56) |

The **892 crops cover 71 dates** and two IFCB units. There were 500 Chaetoceros and 392 Pyramimonas crops. Thalassionema had two crops from one date, and Leptocylindrus and Proboscia/Rhizosolenia lacked direct labels here. Each of 20 fitted heads reproduced its predictions on 953 previously scored WHOI crops before use on SYKE. Each vote combined five fits using 100 labels per group per fit. Predictions outside the observed two groups counted as errors. [Cohort audit](audit.json) · [Frozen model record](frozen.json)

Most of the gain came from **single Chaetoceros**. Concept recall improved from **18/63 to 48/63**, and Pyramimonas recall stayed at **392/392**. The mixed advantage stayed positive after every one of the 20 one-month omissions, with gains of **2.42–4.14 points**. The Pyramimonas crop counts were concentrated on a few dates. Together these details constrain claims about community-wide transfer. [Monthly sensitivity](leave_month_out.csv)

On single Chaetoceros, mixed voting recovered 30 cases and broke none. An exact logit decomposition across 63 crops and five seeds found that estimated gray level, quarter-turn asymmetry, and grid edge alignment contributed the largest positive terms relative to the cohort median. This describes how the learned head used the inputs. It leaves open whether those inputs correspond to plankton structure, acquisition conditions, or both. [Named score terms](head_trace.json)

The pinned IFCB geometry workflow returned usable references for **832 of 892** crops. Replacing estimated eccentricity fixed **3** and broke **17** mixed-head decisions. That moved macro-F1 from **94.12% to 93.81%** in the eligible subset (paired 95% interval for the change **−1.18 to +0.52 points**). The Med-only edit fixed 3 and broke 21. Here, calibration gains did not translate into a reliable eccentricity intervention. [Measurement diagnostics](measurement_metrics.json)

I switched from a slow full download to publisher-served byte ranges before inference. The versioned URL, range boundaries, duplicate directory bytes, block SHA-256 values and per-member ZIP CRCs were checked. The publisher's whole-file MD5 remains unverified. Med reserved and DA FlowCam remain sealed. [SYKE publication record](https://doi.org/10.5281/zenodo.17601020)

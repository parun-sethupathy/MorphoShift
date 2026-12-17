# WHOI transfer diagnosis

**Decision. Keep the frozen model as the reference.** The WHOI error pattern is concentrated in specific taxon confusions. Neither the available device comparisons nor replacing six estimated measurements accounts for the overall gap.

## Where predictions failed

Using the noise-trained model on released images, recall was lower on WHOI than Red Sea for all five shared groups. The difference ranged from 21.25 percentage points for Thalassionema to 46.46 points for Chaetoceros. Both cohorts used the same class head. They have different sampling designs and taxon mixtures within the mapped groups.

- The model called 270 of 500 Leptocylindrus and 170 of 500 Proboscia/Rhizosolenia crops Tenuicylindrus. It called 192 of 500 Thalassionema crops Asterionellopsis. Together these are 632 of 1,178 predictions outside the five evaluated groups.
- WHOI recall for generic publisher-labeled Chaetoceros was 66.3% across 160 crops. C. danicus recall was 5.5% across 91. Generic Pyramimonas reached 58.6% across 319, versus 26.5% on 181 P. longicauda crops. These labels differ in taxonomic precision.
- WHOI Leptocylindrus had a median log area 1.87 Med fitting IQRs smaller than the Red Sea group. Median log minor-axis length was 1.66 IQRs smaller. The same tagged Python workflow supplies the compared geometry measurements. Pixel size, taxon mix and sampling conditions can all affect the comparison.

[Taxon recall](collection_recall.csv) · [Confusions](whoi_confusions.csv) · [Publisher labels](whoi_publisher_labels.csv) · [Measurements](measurement_shift.csv)

## What the device comparison can support

IFCB1 and IFCB5 supplied 2,231 of 2,500 WHOI crops. I used exploratory support thresholds of at least ten images and five dates per device in each matched cell. Weighting both instruments to the same mix of publisher label and calendar quarter gave pooled recall of 37.44% for IFCB1 and 38.10% for IFCB5 across 23 cells and 1,910 crops. The out-of-slice rates were 50.72% and 46.81%. The two instruments had zero shared dates and zero cells after requiring the same year and quarter at those thresholds. These descriptive comparisons cannot isolate a hardware effect from acquisition period, sampling or differences within publisher labels.

[Device and season support](device_season_support.csv) · [Same-year support](device_year_season_support.csv) · [Audit metrics](metrics.json)

## Do measured values recover the WHOI errors?

The frozen model reproduced every original WHOI decision. On the 2,499 crops with usable references, I substituted measured area and minor-axis length, then tried all six measured values. These retrospective tests diagnose an already-scored cohort.

| Input to frozen classifier | Macro-F1 | Fixed / broken | F1 change and date-bootstrap 95% interval |
|---|---:|---:|---:|
| Original estimates | 50.74% | — | — |
| Measured area and minor-axis length | 49.47% | 50 / 80 | −1.27 points (−2.22 to −0.34) |
| All six available measurements | 49.67% | 123 / 155 | −1.07 points (−2.49 to +0.33) |

The six values did not rescue the frozen classifier. Seventeen other inputs still take their original values. The edit can also combine values in ways the EBM seldom saw during training. The results identify limits of this replacement strategy and leave the source of the collection difference unresolved.

[Substitution metrics](substitution.json) · [Paired predictions](substitution_predictions.csv)

The next defensible comparison would use shared taxa from comparable acquisition windows across instruments. The required overlap was absent here. Med reserved and DA FlowCam remained sealed.

# MorphoShift grounded extractor pilot

**Decision. Leave Grounding DINO outside the classifier.** It missed the prespecified cell-recall gate. It produced fewer unmatched boxes and did better when the required box overlap was higher. Those results support a narrower localization use case.

The pilot ran Grounding DINO-Tiny with one class-blind prompt, `plankton cell.`, on 400 independently annotated Scottish IFCB crops from four genera and 168 acquisition dates. It compared the same crops with the original DCBM-inspired SLIC ranking and a fixed contrast-ranked grid. All methods had a cap of eight proposals per crop. Defocus and motion blur were simulated. Settings were frozen before scoring and used zero Scottish or Californian calibration rows. [Protocol and review](../083_backbone_challengers/EXTRACTOR_REVIEW.md) · [Scottish box annotations](https://doi.org/10.1093/plankt/fbaf064)

| Proposal method | Clean recall | Defocus recall | Motion recall | Unmatched boxes per clean crop |
|---|---:|---:|---:|---:|
| Contrast grid | **32.42%** | **32.59%** | **32.53%** | 6.63 |
| Grounding DINO-Tiny | 28.49% | 29.41% | 30.44% | **1.12** |
| SLIC regions | 15.08% | 14.57% | 14.66% | 6.98 |

These are macro-genus recalls at a box intersection-over-union threshold of 0.30, with one match allowed for each predicted and reference box. Grounding DINO beat SLIC by 13.41 points on clean crops. Its clean difference from the contrast grid was −3.93 points, with a paired date-bootstrap 95% interval of −7.50 to −0.41 points. Grounding DINO supplied 2.42 proposals per clean crop, compared with 8.00 for the contrast grid. Both operated under the same cap.

At the stricter overlap of 0.50, clean recall was **21.60%** for Grounding DINO, **3.33%** for the grid and **1.21%** for SLIC. This sensitivity describes a gain in finding close matches when the overlap requirement rises. Coverage remains the limiting factor. Grounding DINO's highest-scoring box covered multiple annotated cell centers in 298 of 400 clean crops. Its clean recall at the primary overlap fell to **9.67%** on crops with nine or more cells. Individual-cell recall therefore varied substantially with chain length and genus.

The comparison tests cell localization on an inspected cohort and uses simulated blur. It gives no estimate of a taxonomic F1 gain. There was no concept-head retraining or Californian follow-up after the gate failed. Med's reserved test and DA FlowCam stayed sealed.

Independent review passed after fixing Windows package access, filtering out punctuation-only detector scores, and binding cached proposals to the frozen settings. Replayed all **14,400** proposal comparisons with a second matching implementation, and verified **36** metric groups. [Results and intervals](metrics.json) · [Verification](verification.json) · [Frozen inputs](config.json)

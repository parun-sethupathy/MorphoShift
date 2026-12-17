# MorphoShift concept glossary

The names below describe the measurement or proxy each value represents. IFCB V2 and V4 values are model estimates tied to archived extractor outputs. Direct pixel values describe the crop. Pixel lengths and volumes need instrument calibration before conversion to physical units. A crop may show one cell, several cells or a partial organism.

The two linked ellipse measurements use native pixel lengths. In the pilot, changing the short-to-long axis ratio updates short-axis length and eccentricity together while holding the long axis fixed. Camera ID, view condition, brightness, and image quality proxies are reported separately. The original gray-level concept ID remains in the glossary for compatibility.

| ID | Display label | Units | Reference | At classifier interface | Scope and limit |
|---|---|---|---|---|---|
| `Area` | Largest segmented region area | px² | IFCB V4 (estimated) | class_input, log1p | The footprint of the largest segmented region in the crop. |
| `Eccentricity` | Largest region ellipse eccentricity | ratio | IFCB V4 (estimated) | class_input, identity | Zero is circular. Values near one describe an elongated fitted ellipse. |
| `Solidity` | Largest region hull fill | ratio | IFCB V4 (estimated) | class_input, identity | Region area divided by convex-hull area. It depends on the outline. |
| `numBlobs` | Segmented region count | regions | IFCB V4 (estimated) | class_input, log1p | Counts separate connected regions in the crop. One region can contain multiple cells. The model estimate can be fractional. |
| `FeretDiameter` | Largest region caliper span | px | IFCB V4 archive (estimated) | class_input, log1p | Maximum span across the region outline. This uses the V4 archive field. |
| `MinorAxisLength` | Largest region ellipse short axis | px | IFCB V4 (estimated) | class_input, log1p | The full short-axis length of the fitted ellipse. It is a footprint measurement in pixels. |
| `Extent` | Largest region bounding-box fill | ratio | IFCB V4 (estimated) | class_input, identity | Fraction of the axis-aligned bounding rectangle filled by the region. It can change under rotation. |
| `Area_over_PerimeterSquared` | Largest region contour compactness | ratio | IFCB V4 (estimated) | class_input, identity | Area divided by perimeter squared. Boundary noise can affect it. |
| `texture_entropy` | Pixel-intensity entropy | IFCB V2 units | IFCB V2 (estimated) | class_input, identity | Intensity-distribution statistic from the extractor's brightness-adjusted texture input. It does not describe where pixels occur. |
| `texture_average_contrast` | Pixel-intensity contrast statistic | IFCB V2 units | IFCB V2 (estimated) | class_input, identity | Contrast statistic from the extractor's texture input. Its stability under camera changes must be checked. |
| `texture_average_gray_level` | Average gray-level statistic | IFCB V2 units | IFCB V2 (estimated) | quality, identity | Predicted IFCB texture brightness statistic. It can reflect exposure. The challenger presents it as a quality diagnostic. |
| `mirror_asymmetry_over_span` | Contour mirror difference per caliper span | ratio | IFCB V2 / V4 (estimated) | class_input, identity | Largest-region contour discrepancy under V2 major-axis reflection, divided by V4 caliper span. Both segmentations can affect it. |
| `half_turn_asymmetry_over_span` | Contour half-turn difference per caliper span | ratio | IFCB V2 / V4 (estimated) | class_input, identity | Largest-region contour discrepancy after a 180-degree turn, divided by V4 caliper span. |
| `quarter_turn_asymmetry_over_span` | Contour quarter-turn difference per caliper span | ratio | IFCB V2 / V4 (estimated) | class_input, identity | Largest-region contour discrepancy after a 90-degree turn, divided by V4 caliper span. |
| `gray_level_skew` | Pixel-intensity third moment | IFCB V2 units | IFCB V2 (estimated) | class_input, identity | Uses the archived texture third-moment field. Its historical ID does not imply standardized skewness. |
| `estimated_biovolume` | Volume estimated from a 2D outline | px³ | IFCB V4 (estimated) | class_input, log1p | The extractor estimates volume from the largest region outline. A physical volume needs verified instrument calibration. |
| `grid_edge_density` | Image grid edge fraction | fraction | Direct pixels (direct) | class_input, identity | Fraction of valid stencil locations in local tiles above the fixed gradient threshold, pooled over the 384 px canvas by valid tile area. |
| `grid_edge_alignment` | Image grid edge-direction agreement | ratio | Direct pixels (direct) | class_input, identity | Local gradient-direction agreement pooled over the 384 px canvas. Flat tiles contribute zero. |
| `grid_repetition_strength` | Image grid repetition score at 4–16 canvas pixels | correlation | Direct pixels (direct) | class_input, identity | Best positive intensity correlation at lags 4, 8, 12 or 16 along the canvas axes within each tile, averaged by valid tile area. |
| `contrast_vertical_reflection_difference` | Top-to-bottom image contrast difference | ratio | Direct pixels (direct) | class_input, identity | Reflect the centered contrast image top to bottom. Zero means identical patterns under this operation. |
| `contrast_horizontal_reflection_difference` | Left-to-right image contrast difference | ratio | Direct pixels (direct) | class_input, identity | Reflect the centered contrast image left to right. Zero means identical patterns under this operation. |
| `contrast_half_turn_difference` | Image contrast half-turn difference | ratio | Direct pixels (direct) | class_input, identity | Compare centered contrast to a 180-degree turn. This describes the crop pattern. |
| `contrast_quarter_turn_difference` | Image contrast quarter-turn difference | ratio | Direct pixels (direct) | class_input, identity | Compare centered contrast to a 90-degree turn. This describes the crop pattern. |

[WHOI feature-file definitions](https://github.com/hsosik/ifcb-analysis/wiki/feature-file-documentation) · [MedPlanktonSet data descriptor](https://www.nature.com/articles/s41597-025-05973-y) · [Machine-readable glossary](concept_glossary.json)

"""Display names and linked edits for the frozen MorphoShift concept IDs."""

import numpy as np

BRIGHTNESS = "texture_average_gray_level"
PAIR = ("MinorAxisLength", "Eccentricity")

# Units here describe the public value. Log transforms apply at the model boundary.
FIELDS = (
    ("Area", "Largest segmented region area", "px²", "IFCB V4", "log1p", "The footprint of the largest segmented region in the crop."),
    ("Eccentricity", "Largest region ellipse eccentricity", "ratio", "IFCB V4", "identity", "Zero is circular. Values near one describe an elongated fitted ellipse."),
    ("Solidity", "Largest region hull fill", "ratio", "IFCB V4", "identity", "Region area divided by convex-hull area. It depends on the outline."),
    ("numBlobs", "Segmented region count", "regions", "IFCB V4", "log1p", "Counts separate connected regions in the crop. One region can contain multiple cells. The model estimate can be fractional."),
    ("FeretDiameter", "Largest region caliper span", "px", "IFCB V4 archive", "log1p", "Maximum span across the region outline. This uses the V4 archive field."),
    ("MinorAxisLength", "Largest region ellipse short axis", "px", "IFCB V4", "log1p", "The full short-axis length of the fitted ellipse. It is a footprint measurement in pixels."),
    ("Extent", "Largest region bounding-box fill", "ratio", "IFCB V4", "identity", "Fraction of the axis-aligned bounding rectangle filled by the region. It can change under rotation."),
    ("Area_over_PerimeterSquared", "Largest region contour compactness", "ratio", "IFCB V4", "identity", "Area divided by perimeter squared. Boundary noise can affect it."),
    ("texture_entropy", "Pixel-intensity entropy", "IFCB V2 units", "IFCB V2", "identity", "Intensity-distribution statistic from the extractor's brightness-adjusted texture input. It does not describe where pixels occur."),
    ("texture_average_contrast", "Pixel-intensity contrast statistic", "IFCB V2 units", "IFCB V2", "identity", "Contrast statistic from the extractor's texture input. Its stability under camera changes must be checked."),
    (BRIGHTNESS, "Average gray-level statistic", "IFCB V2 units", "IFCB V2", "identity", "Predicted IFCB texture brightness statistic. It can reflect exposure. The challenger presents it as a quality diagnostic."),
    ("mirror_asymmetry_over_span", "Contour mirror difference per caliper span", "ratio", "IFCB V2 / V4", "identity", "Largest-region contour discrepancy under V2 major-axis reflection, divided by V4 caliper span. Both segmentations can affect it."),
    ("half_turn_asymmetry_over_span", "Contour half-turn difference per caliper span", "ratio", "IFCB V2 / V4", "identity", "Largest-region contour discrepancy after a 180-degree turn, divided by V4 caliper span."),
    ("quarter_turn_asymmetry_over_span", "Contour quarter-turn difference per caliper span", "ratio", "IFCB V2 / V4", "identity", "Largest-region contour discrepancy after a 90-degree turn, divided by V4 caliper span."),
    ("gray_level_skew", "Pixel-intensity third moment", "IFCB V2 units", "IFCB V2", "identity", "Uses the archived texture third-moment field. Its historical ID does not imply standardized skewness."),
    ("estimated_biovolume", "Volume estimated from a 2D outline", "px³", "IFCB V4", "log1p", "The extractor estimates volume from the largest region outline. A physical volume needs verified instrument calibration."),
    ("grid_edge_density", "Image grid edge fraction", "fraction", "Direct pixels", "identity", "Fraction of valid stencil locations in local tiles above the fixed gradient threshold, pooled over the 384 px canvas by valid tile area."),
    ("grid_edge_alignment", "Image grid edge-direction agreement", "ratio", "Direct pixels", "identity", "Local gradient-direction agreement pooled over the 384 px canvas. Flat tiles contribute zero."),
    ("grid_repetition_strength", "Image grid repetition score at 4–16 canvas pixels", "correlation", "Direct pixels", "identity", "Best positive intensity correlation at lags 4, 8, 12 or 16 along the canvas axes within each tile, averaged by valid tile area."),
    ("contrast_vertical_reflection_difference", "Top-to-bottom image contrast difference", "ratio", "Direct pixels", "identity", "Reflect the centered contrast image top to bottom. Zero means identical patterns under this operation."),
    ("contrast_horizontal_reflection_difference", "Left-to-right image contrast difference", "ratio", "Direct pixels", "identity", "Reflect the centered contrast image left to right. Zero means identical patterns under this operation."),
    ("contrast_half_turn_difference", "Image contrast half-turn difference", "ratio", "Direct pixels", "identity", "Compare centered contrast to a 180-degree turn. This describes the crop pattern."),
    ("contrast_quarter_turn_difference", "Image contrast quarter-turn difference", "ratio", "Direct pixels", "identity", "Compare centered contrast to a 90-degree turn. This describes the crop pattern."),
)
IDS = tuple(field[0] for field in FIELDS)
CLASS_IDS = tuple(name for name in IDS if name != BRIGHTNESS)


def paired_slots(major_px, short_to_long):
    """Return EBM values in PAIR order from positive axes in native pixels."""
    major, ratio = np.broadcast_arrays(
        np.asarray(major_px, dtype=np.float64), np.asarray(short_to_long, dtype=np.float64)
    )
    if not (np.isfinite(major).all() and np.isfinite(ratio).all()
            and (major > 0).all() and ((ratio > 0) & (ratio <= 1)).all()):
        raise ValueError("Require a positive finite major axis and ratio in (0, 1]")
    return np.stack((np.log1p(major * ratio), np.sqrt((1 - ratio) * (1 + ratio))), axis=-1)


def edit_ratio(values, major_px, short_to_long):
    """Edit the linked ellipse at fixed major-axis length using stable concept IDs."""
    if set(values) != set(CLASS_IDS):
        raise ValueError("Expected the 22 named classifier inputs")
    return {**values, **dict(zip(PAIR, paired_slots(major_px, short_to_long), strict=True))}


def glossary():
    entries = []
    for name, label, units, reference, transform, definition in FIELDS:
        entries.append({
            "id": name, "label": label, "units": units, "reference": reference,
            "model_transform": transform, "scope_and_limit": definition,
            "value_source": "direct" if reference == "Direct pixels" else "estimated",
            "challenger_role": "quality" if name == BRIGHTNESS else "class_input",
        })
    return entries


def classifier_vector(values):
    """Serialize exactly the challenger concept values in fitted order."""
    if set(values) != set(CLASS_IDS):
        raise ValueError("Expected exactly the named classifier inputs")
    row = np.asarray([values[key] for key in CLASS_IDS], dtype=np.float64)
    if row.shape != (22,) or not np.isfinite(row).all():
        raise ValueError("Expected 22 finite scalar values")
    return row


def prediction_record(head, values, quality, ellipse=None):
    """Keep quality flags outside the vector used to predict and edit."""
    if tuple(head.feature_names_in_) != CLASS_IDS:
        raise ValueError("Classifier input schema changed")
    row = classifier_vector(values)
    entries = []
    for field in glossary():
        name = field["id"]
        if name in values:
            value = float(row[CLASS_IDS.index(name)])
            display = float(np.expm1(value)) if field["model_transform"] == "log1p" else value
            entries.append({**field, "value": display, "model_value": value})
    scores = head.decision_function(row[None, :])[0]
    return {"class": str(head.classes_[np.argmax(scores)]), "scores": scores.tolist(),
            "concepts": entries, "ellipse": ellipse, "quality": dict(quality)}

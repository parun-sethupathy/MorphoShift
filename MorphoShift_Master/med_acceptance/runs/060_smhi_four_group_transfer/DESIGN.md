# Transport WHOI calibration to unscored SMHI crops

The SMHI archive failed the five-group acquisition-day rule in run 051 before inference. Test a separate four-group transfer diagnostic using the four groups that passed. Keep all five calibrated outcomes in competition. A prediction of Thalassionema on this slice is an error. The four-group scores are distinct from the original five-group benchmark.

Select up to 500 crops per group from run 051's audited inventory by round-robin date and stable hashes. Remove duplicate decoded crops and verify archive checksum, ROI isolation, readable pixels, and at least 50 crops across ten dates per group. Freeze the manifest before scoring.

Reuse the frozen run 044 noise-trained encoder, concept forecasts and EBM. The source comparator is a five-way logistic head trained on the Med fitting role. The WHOI head ensemble averages probabilities from the five existing 125-label training sets in run 056, using the same five-way logistic recipe. This evaluates transport of those calibration heads. The union of WHOI labels across ensemble members exceeds 125. Score both image and 23-concept heads. No SMHI labels enter fitting or threshold selection. Report paired acquisition-day intervals for WHOI versus Med heads. Med reserve and FlowCam remain sealed.

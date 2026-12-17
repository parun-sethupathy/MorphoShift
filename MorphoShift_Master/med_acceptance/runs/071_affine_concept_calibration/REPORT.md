# Calibrating six geometry estimates

Mixed monotone calibration reduced mean normalized measurement error by **2.08% on WHOI** and **0.78% on Red Sea**. Both missed the required 5%. Refitting the class head left scores almost unchanged at **76.38%** and **82.35% macro-F1**, compared with **76.29%** and **82.32%** without calibration.

Med-only calibration reduced error by 3.56% on Red Sea and 0.16% on WHOI. WHOI-only calibration increased error by 1.19% on WHOI and 9.39% on Red Sea. No map earned adoption. Each calibration used 500 ROI measurements per seed without class labels. The class refits reused their fixed mixed label budgets. [Metrics](metrics.json) · [Design](DESIGN.md)

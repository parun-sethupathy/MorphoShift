# Train on paired eccentricity edits

Showing the mixed head measured eccentricity during training made the edit less harmful. On later WHOI, edits went from **12 fixed and 16 broken** to **6 fixed and 2 broken**. Edited macro-F1 rose from **76.03% to 76.99%**. On Red Sea, it rose from **81.94% to 82.54%**, with **5 fixed and 8 broken**. Unedited scores stayed within 0.5 points of the original head.

The paired arm missed the one-point edit-improvement gate on both sites. Compared with its own unedited score, the edit added only **0.45 points on WHOI** and **0.11 on Red Sea**. The shuffled arm scored **75.46%** and **82.51%** after editing. The strongest effect was a reduction in collateral errors on WHOI. The data do not support routine eccentricity edits. [Metrics](metrics.json) · [Design](DESIGN.md)

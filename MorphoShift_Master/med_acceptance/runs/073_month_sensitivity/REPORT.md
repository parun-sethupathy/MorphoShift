# Mixed calibration by acquisition month

Removing one acquisition month at a time left the SMHI concept gain positive in all **27 of 27** comparisons, with a range of **+3.02 to +5.40 macro-F1 points** versus the Med-only head. On Red Sea the gain held in **14 of 15** comparisons. The range was **−0.38 to +4.43 points**. On later WHOI the mixed concept head remained below the WHOI-only head in all **76 of 76** comparisons, with losses of **0.68 to 1.46 points**.

April 2025 was the Red Sea omission that reversed the gain. It contained **412 of 429 Leptocylindrus crops**. Once those crops were removed, mixed training lost **5.80 class-F1 points** for the remaining 17 Leptocylindrus crops. Uneven support also matters on SMHI. The 500 Pyramimonas crops span 20 dates, with concentration equivalent to about **3.08 equally represented dates** by the inverse sum of squared crop shares. This measures sampling concentration and does not estimate statistical independence. [Class support by acquisition period](class_acquisition_support.csv)

The same frozen predictions were rescored without refitting. Every omission retained all represented categories. These overlapping comparisons are a sensitivity check for concentrated acquisition effects. They are not independent replications. [Metrics](metrics.json)

# Source-only visual plausibility review

Reviewed `source_quantile_panel.png` before any class-outcome model was fit. The panel uses the fixed source-training sample only, with the nearest images to the 1st, 50th, and 99th percentile for each candidate. It is an AI visual screen, not independent concept annotation.

- Mirror and half-turn asymmetry: high-end examples have obvious separated components or projections, which is compatible with larger reflection/rotation differences. Low-end examples often look simple or line-like. This supports plausibility but does not verify the V2/V4 ratio at pixel level.
- Quarter-turn asymmetry: a round low-end particle versus a long thin high-end particle is directionally plausible.
- Gray-level skew: examples differ in their bright/dark interior arrangement, but visual inspection cannot validate the exact histogram moment.
- Estimated biovolume: the low-end particle is thin, and the high-end example has a larger multi-cell body. This remains an algorithmic 3-D estimate, not a measured volume.

All five are retained under the predeclared numerical rule. No class labels or development scores were used to retain them. The review does not justify a biological or causal claim.

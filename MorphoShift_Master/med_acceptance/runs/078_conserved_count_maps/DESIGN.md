# Count maps that preserve the pooled estimate

Use frozen run 076 predictions. Keep each pooled prediction fixed, allocate it uniformly, by the totals-only grid's relative tile values, or by the box-supervised grid's relative tile values. Relative tile values must be nonnegative and sum to one. Every resulting map must sum back to its original pooled estimate. No head is refit.

Compare per-crop mean absolute tile error and error on occupied tiles. Use the same date-block paired intervals and report by genus. A useful localization signal is a reduction of at least 10% in mean error on occupied tiles relative to the totals-only allocation, with a positive paired lower bound within each genus. The maps diagnose a fixed whole-crop count and cannot independently verify each detected cell. The Scottish cohort has already been inspected. This is a diagnostic use of it.

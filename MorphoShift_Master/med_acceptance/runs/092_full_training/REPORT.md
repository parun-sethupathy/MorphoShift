# Full-training refit of the frozen architecture

Decision: keep the run 044 checkpoint as primary. The refit used 27,385 original Med training crops and the same 5,000 archived noise views, with the frozen Swin-Tiny encoder, three supervised concept projection seeds, the 23 named inputs, and an EBM with three pairwise terms. The full-data image-only comparator used the same fitting crop and augmentation budget.

| Development condition | Frozen CBM | Full-data CBM | Frozen image-only | Full-data image-only |
|---|---:|---:|---:|---:|
| Clean, 9,598 crops | 88.19% | 88.93% | 96.16% | 96.75% |
| Gaussian noise, 1,000 class-stratified crops | 89.17% | 89.74% | 96.09% | 96.15% |
| Motion blur, same 1,000 crops | 77.68% | 86.08% | 91.91% | 89.98% |

Values are macro-F1. The refit improved clean macro-F1 by 0.73 percentage points with a paired station-day 95% interval of −0.95 to +2.88 points. It missed the predeclared clean requirement of at least +1 point with a positive lower bound. Gaussian noise and motion scores and concept error passed their gates. The +8.40 point motion gain versus the frozen CBM had a paired interval of +5.24 to +12.21 points. The refit still trailed its matched image-only control by 3.90 motion points. The stress cohort has different class proportions and selection from the historical 7,790-crop stress set. This run did not assess defocus.

The fit completed with a Windows Joblib temporary resource-tracker message. Checkpoint reload replayed all 46,392 class decisions and reproduced the metrics. Neither test reserve was evaluated. [Configuration](config.json) · [Metrics](metrics.json) · [Verification](verification.json)

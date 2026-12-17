# Explicit other class

Training an explicit other class reduced false acceptance. Each unknown crop was scored with its publisher folder excluded from fit. Each of 45 train and score configurations shared the known-label budget and held out all scoring dates. Known rates are averaged across nine excluded-folder conditions.

| Head | Known acceptance | Known correct and accepted | Neighbor acceptance | Nuisance acceptance |
|---|---:|---:|---:|---:|
| Concept | 92.48% | 73.37% | 68.44% | 59.32% |
| Image-only | 88.87% | 79.00% | 65.94% | 46.05% |

The concept head kept enough known crops and missed the unknown limit. The image-only head missed both limits. Verified fits excluded the held-out folder and scoring dates and recomputed rates from saved predictions. [Metrics](metrics.json) · [Design](DESIGN.md)

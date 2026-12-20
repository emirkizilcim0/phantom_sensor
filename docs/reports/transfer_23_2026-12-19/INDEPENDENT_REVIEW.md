# Transfer 23 independent review

**Decision.** Keep T19 as the research comparator. A small CPU study of human location feasibility is justified. The robot's ability to reach a cell is a separate navigation question.

I checked every file hash listed in the T23 lock, verified endpoint labels against stored walks, recomputed errors from candidate IDs and verified T23 preserved T19's three centers on both moving, causal-LiDAR splits. The primary failure reproduces. Ordinary first hits rose from 38.3% to 39.6% and misses over 6 m fell from 98 to 96. P90 rose from 8.041 to 8.047 m. Matched misses rose from 62 to 72. Any-three coverage stayed 70.8% ordinary and 65.1% matched.

## What the 72 flagged large misses mean

The following classes are mutually exclusive. The simulator makes the observation window an enclosed world. The 14.4 m prediction grid can extend beyond that world. Clearance uses the study's 30 cm cutoff. Connectivity uses four-neighbor components at this clearance within the simulated window.

| Ordinary test category | T19 first center | First center on >6 m miss | True endpoint |
|---|---:|---:|---:|
| Outside simulation window | 57 | 41 | 0 |
| Inside, insufficient clearance | 78 | 27 | 0 |
| Clear but disconnected from robot | 45 | 4 | 94 |
| Clear and connected | 204 | 26 | 290 |

On the matched test, 33 of 192 true endpoints were disconnected too. A hidden person may stand on the other side of a barrier without a traversable path from the robot. Connectivity should not veto a human location. Center validity also does not establish whether a whole two-meter region is empty or obstructed.

## Truth-assisted diagnostics

Promote the first of T19's three candidates satisfying the rule, retaining the original if none qualify. These checks use the ground-truth simulator map after evaluation. They are exploratory, unavailable at inference, and do not estimate what a network can learn.

| Rule | Ordinary P90 | Ordinary >6 m | Ordinary first hit | Matched P90 | Matched >6 m | Matched first hit |
|---|---:|---:|---:|---:|---:|---:|
| Original | 8.04 | 25.5% | 38.3% | 7.61 | 32.3% | 32.8% |
| Inside window | 7.57 | 20.3% | 42.7% | 7.58 | 31.8% | 33.3% |
| Inside and clear | 7.64 | 20.1% | 40.4% | 7.52 | 32.8% | 30.2% |
| Inside, clear and connected | 7.72 | 20.3% | 39.6% | 7.52 | 32.3% | 31.8% |

The boundary alone explains most of the diagnostic opportunity. This creates a risk of learning the simulator's fixed window dimensions. Of 98 large misses, 29 had another center within 2 m and 32 had all three beyond 6 m.

## Control caveats

The full model's map-only and geometry-only interventions in t23_train.sample retain the per-subcarrier time mean. ListenEncoder.static can use it. The separately trained map twin bypasses the listen encoder and remains useful. The Wi-Fi-only condition blanks the map after map-dependent trust features have been computed. The pose control changes geometry without recomputing all pose-conditioned evidence. Repeat these interventions before relying on their exact effect sizes. T19 intact first hits still exceeded full within-building shuffle by 6.0 points [0.8, 11.2] on ordinary causal-LiDAR walks. This does not isolate receiver motion. The movement finding remains inconclusive.

## Recommended next decision

Train a small auxiliary head on T23 development data only to estimate human standability and whether switching improves localization. Preserve all three T19 regions. Compare against original order, a range-only baseline and a scan-only model. Keep robot reachability separate. Use held-out buildings, including matched validation, and check for near-robot collapse. Require ordinary large-error improvement with no observed first-hit loss and no matched regression before spending on fresh confirmation. Vary window sizes and robot offsets in independent confirmation. Do not supply crop bounds, simulator masks or true occupancy at inference.

Reproduce with python -B simulation/v6next/t23_independent_review.py. In independent_review.json the first, truth and big arrays follow the table order above. Each metric lists estimate, change versus T19 and paired building 95% interval endpoints. These exploratory comparisons use 5,000 draws without multiplicity correction.

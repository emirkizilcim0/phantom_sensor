# Transfer 18 • Learning the second and third search regions

**Decision** Retain the existing simulator default. T18 increased three-region coverage from 253 to 258 of 384 walks. The gain of 1.30 percentage points (paired 95% interval −2.60 to +5.21) missed the predeclared five-point target and the lower bound crossed zero. Coverage with a clear center fell 3.65 points, exceeding the allowed two-point loss.

![Search results and first-choice error decomposition](search.png)

## Training and evaluation

The first center and heatmap come from the frozen T14 expert. For the second center, three neural rankers trained only on the 459 walks missed by T14's first center. For the third, three additional rankers trained on the 288 walks missed by both the first and selected second centers. Each model estimates coverage, clearance and endpoint density. The scorer explicitly penalizes overlap using the learned coverage kernel. In operation it always produces three distinct centers without being told whether earlier centers succeeded. All three refer to one timestamp. This study does not simulate driving to check each location.

Training reused 832 walks in 104 T12, T14 and T15 training buildings. Earlier experts were trained on overlapping training data. Validation used 160 walks in 20 new buildings. We froze checkpoints and settings before generating 48 more procedural buildings, eight walkers evaluated separately in each. The generator excluded duplicate seeds and occupancy and window fingerprints from earlier T9–T17 manifests. All test walks passed the scheduled visibility and collision audit. The system receives three four-second observations on one L-shaped route, with one fixed transmitter, one receiver, no prior map or reference trace. No fourth observation was used. Outcomes apply to simulated hidden walkers, not presence detection, simultaneous people or hardware.

## Independent test

| Method | First center | First two | All three | Clear hit |
|---|---:|---:|---:|---:|
| T12 | 145 | 202 | 251 | 58.1% |
| T14 | 138 | 212 | 253 | 59.4% |
| T15 | 128 | 169 | 206 | 50.3% |
| T17 | 132 | 201 | 252 | 61.2% |
| T18 | 138 | 213 | 258 | 55.7% |
| T18, explicit overlap penalty disabled | 138 | 211 | 261 | 57.0% |
| T14 map-only | 101 | 187 | 237 | 51.8% |
| T18, all radio inputs shifted within room | 90 | 161 | 217 | 45.6% |
| T18, only alternatives use shifted radio | 138 | 194 | 237 | 50.3% |

A hit requires a center within 2 m. A clear hit also requires more than 30 cm of true obstacle clearance at that center. T18 gained 30 walks but lost 25 that T14 covered. The second center recovered 75 vs 74 and the third 45 vs 41. These conditional sets differ after the second pick. The fraction of walks with any two centers closer than 2 m fell from 28.4% to zero. This did not eliminate all circle overlap. Alternative-center clearance fell from 71.4% to 59.2%. Removing the explicit inference penalty left the training penalty in place and recovered three additional walks. Excess separation is a plausible cost, but the ablation alone cannot establish causation.

Median first error was 2.97 m, P90 7.88 m for both models by design. If we retrospectively take the best of three, P90 fell from 4.31 to 3.68 m (change −0.63 m, exploratory 95% interval −1.39 to +0.08). The robot does not know which center is best. Intervals resample all eight walks from each of 48 buildings together, 5,000 times.

## Why large errors persist

- Among 103 first-choice misses beyond 6 m, 84 had a bearing error above 90°. Of these 84, 71 had absolute range error under 2 m. The T18 alternatives recovered 33 of the 84, vs 28 with T14. Across all 103 large misses, the counts were 42 and 34.
- The median T14 heatmap mass within 2 m of truth was 10.0% on large misses and 31.0% on first hits. Only 58 of the 103 large misses were covered even by pooling proposals from T12, T14, T15, T17 and T18 using truth to pick the winner. This diagnostic shows limitations of the available candidates. It is not a sensing bound.
- First hits fell from 50.4% inside 4 m of the receiver to 28.1% at greater range. The correlation is descriptive. Geometry alone makes a bearing mistake more costly at greater distances.
- All eight map-only predictions were identical within each room. Matching the actual Wi-Fi observation instead of reassigning first predictions across the seven other walks improved bearing within 45° from 43.0% to 53.4% (gain +10.4 points, 95% interval +6.3 to +14.8). Mean absolute transmitter-range error decreased by 0.56 m and receiver-range error by 0.12 m. The 45° metric is different from binary left/right classification. These are exploratory comparisons, not direct angle-of-arrival measurements.

Next experiment: distinguish direction earlier in the model. Hold range bands approximately constant, vary bearing, and supervise a distribution over angular sectors jointly with the endpoint map. Check whether differing receiver positions resolve directional ambiguity beyond map-only and shuffled observations. Keep clearance and clear-hit requirements.

## Artifacts

The model is in models/fallback_search.py. Scripts are in simulation/v6next. Run with python -B from the repository root in a separate reproduction workspace. Order was t18_data.py val, t18_fit.py, t18_checks.py, t18_data.py test, t18_eval.py, t18_diagnostics.py, t18_plot.py. Validation replay verified conditional counts, first-center identity, distinct picks, and identical predictions after truth-label perturbation.

Checkpoints, settings, predictions, test_report.json and diagnostics.json are in slam_out/v6_next/transfer_18. Bulky data are in D:/kiroshi_cache/v6_next/transfer_18. Pygame and existing checkpoints remain unchanged.

# Transfer 29 | Can local corrections improve the first estimate?

**20 December 2026 · Primary test failed.** Keep the existing Pygame T26 single funnel and T24 recommendations. The correction passed the matched-set safeguards but failed to produce the required increase in clear hits on ordinary unseen buildings. The new weights remain available offline.

A clear hit means the first predicted point is within 2 m of the walker and has more than 30 cm of floor clearance. All counts include missions where the correction model kept the original point. The 432 simulated walks cover 54 previously unseen procedural buildings. Every mission has one never-seen walker. This study does not measure detection recall or accuracy with multiple people.

## Results

| Metric | Ordinary baseline | Ordinary T29 | Range-matched baseline | Range-matched T29 |
|---|---:|---:|---:|---:|
| Walks | 288 | 288 | 144 | 144 |
| First clear hit | 82 (28.5%) | 81 (28.1%) | 20 (13.9%) | 22 (15.3%) |
| First point clear | 71.9% | 72.9% | 66.7% | 69.4% |
| First within 1 m | 15.3% | 15.3% | 6.9% | 7.6% |
| First within 2 m | 35.1% | 35.1% | 20.8% | 21.5% |
| Any of three within 2 m | 69.1% | 69.1% | 50.0% | 50.7% |
| Any of three clear and within 2 m | 55.2% | 54.9% | 38.2% | 39.6% |
| Walker inside funnel | 72.6% | 72.6% | 48.6% | 48.6% |
| Median error | 3.25 m | 3.25 m | 5.63 m | 5.57 m |
| P90 error | 7.56 m | 7.56 m | 8.99 m | 8.99 m |
| Errors over 6 m | 67 | 68 | 59 | 59 |

![Paired changes by building](comparison.png)

The model moved 29 ordinary first points and 17 matched first points. On ordinary walks it gained one clear hit and lost two. The resulting change was −0.35 percentage points (95% interval −1.74 to +0.69), below the required +2 points with a positive lower bound. One additional error exceeded 6 m. Matched walks gained two clear hits and lost none (+1.39 points, interval 0.00 to +3.47). These are paired building bootstrap intervals. The 16-building validation gain of three clear hits did not replicate on the ordinary set.

## What the radio contributed

The full stack with intact radio streams beat the same stack with Wi-Fi exchanged between walks in ordinary buildings. First hits within 2 m improved by 11.1 percentage points (95% interval +4.9 to +17.4), clear hits by 9.4 points (+3.5 to +15.3) and funnel coverage by 17.4 points (+11.1 to +24.7). This control compares intact and mismatched evidence. It does not isolate the gain over a separately trained map-only model.

When walkers in different directions were at nearly equal distances to both radios, the first-hit advantage vanished (0.0 points, interval −4.9 to +4.9). Funnel coverage changed by −4.2 points (−9.0 to 0.0). This is consistent with range or other scene-specific information contributing to the ordinary result. The matched test provides no reliable evidence of direction from Wi-Fi alone.

Holding the original points and funnel fixed and swapping only the correction inputs gave an intact clear-hit advantage of 1.04 points (−0.35 to +2.43) on ordinary walks and 0.69 points (−1.39 to +2.78) on matched walks. Neither interval excludes zero.

## Why larger errors persisted

Validation selected a 61 cm maximum adjustment on a 30 cm grid. Of 126 initial errors above 6 m, **101 were too large** for that adjustment to bring them to 6 m even along an ideal direction. Within the permitted neighborhood, a selector that knew the answer could have added 29 ordinary and 19 matched clear hits while retaining every existing success. T29 gained only one and two respectively, losing two ordinary hits. Both the adjustment radius and the learned selection matter.

| Additional clear hits possible with perfect selection | Ordinary | Range-matched |
|---|---:|---:|
| Within 0.61 m | 29 | 19 |
| Within 1.21 m | 47 | 27 |
| Within 2.41 m | 78 | 34 |

This diagnostic uses hidden geometry and true positions only after scoring. It estimates opportunity for the tested grid and sector. It is not achievable performance.

**Recommendation.** Keep one funnel. Before training another correction model, test whether the robot can distinguish widely separated candidates inside that sector using the existing stop sequence. Compare to a map-only model and swaps matched by both radio ranges. Also measure how often the correct location is excluded by the sector itself. If the candidate comparison fails on development buildings, prioritize acquiring a more informative observation over further local adjustments.

## Verification and artifacts

The independent audit checked disjoint seeds, building and window hashes, final packet timing, saved targets, frozen T24 points and the T26 single-sector geometry. All 432 first predictions were inside their original sectors. The other two recommendations stayed fixed. The generator reported zero visibility or collision violations.

[Methods and commands](METHODS.md) · [Ordinary report](../../../slam_out/v6_next/transfer_29/test_report.json) · [Matched report](../../../slam_out/v6_next/transfer_29/matched_report.json) · [Audit results](../../../slam_out/v6_next/transfer_29/checks.json) · [Weights](../../../slam_out/v6_next/transfer_29/weights.pt)

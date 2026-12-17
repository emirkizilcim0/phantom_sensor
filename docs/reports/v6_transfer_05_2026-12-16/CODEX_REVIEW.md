# Independent Transfer 05 review · 17 December 2026

**Decision.** Stop scaling the current ranker. The pilot failed its declared criteria. Preserve it as a negative result and keep the Pygame option experimental. The experiment leaves open whether continuous movement during a listen supplies useful spatial information.

I reconstructed the current target at each stop from the manifest and mission site IDs. I checked the saved choices against the independent hit calculation, reran the frozen temporal network and trust model on CPU, and reproduced all 2,864 final choices. No fitting, new rendering, installation or change to the original evaluation was performed. [Reproducible audit](audit_t5.py) · [Original report](../../../slam_out/v6_next/transfer_05/RESULTS.md) · [Protocol](../../../slam_out/v6_next/transfer_05/PROTOCOL.md)

## What changed the decision?

| Test on 12 unseen procedural buildings | First choice within 2 m |
|---|---:|
| Map only | 31.29% |
| Temporal model with learned trust | 34.23% |
| Exact expected shuffle within building, motion and walking condition | 34.11% |
| Earlier observations corrupted, latest kept (20 permutations) | 34.21% |
| Temporal model with fixed gain | 35.93% |
| Latest listen only with fixed gain | 36.72% |
| Simulated body response removed | 36.85% |
| Every descriptor replaced by its training mean | 36.85% |

These are side-balanced rates. The matched shuffle reported by Claude was 34.12% using 20 permutations. The new exact expectation averages all possible assignments within each group. The gain over the map was 2.94 percentage points with a paired building interval from −6.72 to +13.93. Relative to the 20-permutation shuffle, it was 0.11 points with an interval of approximately zero to +0.40 points. The small pilot is imprecise on the map contrast. The shuffle contrast provides little support for a large incremental Wi-Fi effect under this setup.

The last row is an exploratory intervention. One identical vector across all observations leaves the route, transmitter, timing and map available. It retained 2,718 of 2,864 first choices (94.9%). On validation, replacing Wi-Fi retained 97.0% of choices and changed the rate from 49.13% to 48.57%. The intervention is not an independently trained baseline. The conclusions rely also on the matched shuffle, body removal and donor controls.

- In ten of twelve buildings, the primary model picked exactly the same final region on every mission. Each building had only one route. Across the twelve, 2,788 choices (97.3%) matched the respective building's most frequent choice. This is descriptive, not evidence of memorizing unseen building IDs.
- The overall raw net increase over map was 85 successes. One building contributed +144 and another −85. Variation across buildings dominates.
- In 757 trials the largest of four output logits was “none of the three”. The evaluation correctly followed its forced-choice protocol and selected the strongest spatial candidate anyway. The live display also highlights a point. Poor separation of covered and uncovered cases makes this unsuitable as a calibrated safety decision.
- The temporal radio scores matched exchanged observation pairs at 56.1% (exploratory 95% building interval 45.1–65.7%). The corresponding last-listen result was 56.1%, the no-body control 49.4%, and the planted cue 98.6%. This diagnostic pairs same-building, same-motion, same-walking-condition missions with exactly one distinct correct region each. The eligibility and rooms differ from Transfer 04. Do not directly compare it with that study's 61.6%.

## What “walking” tested

Of the 1,432 walking-designated missions, 97.1% moved at least once. Median total path length was 4.10 m. The report's 1.47 m describes a single nonzero transition. Median net displacement from first to final site was 1.38 m. Using the same final three circles to isolate person movement, 485 walking missions changed their set of valid hits between first and final site. Only 66 had exactly one hit at each endpoint with a different winner. The last two sites yielded 36 such switches. This is a subset diagnostic, not a count of all informative trajectories.

The subject changed sites in the gaps between observations. Pygame allows walking throughout a listen and uses a different scene and receiver pipeline. The current live adapter takes the first 1,000 packets at a stop and then waits for the next stop. Standing still beyond ten seconds does not refresh its location. The smoke test demonstrates execution and independence from the truth overlay, not measured localization accuracy.

## Practical stopping rule

For a near-term demo, show presence, observed-person tracking, remembered tracks, and never-seen search regions as distinct capabilities. A plausible region is a search suggestion. The learned validity variant improved physical feasibility but hurt first-choice accuracy. Keep it separate.

If there is time for one further investigation, use development rooms only. First match Pygame's actual observation cadence, receiver processing and walking during listens. Include crossings between regions with continuous motion and a fixed route. Compare current observations, corrupted history, true history, geometry-only and matched shuffled radio. Evaluate the current position and report motion-to-display delay. Train a new ranker only if actual signals discriminate positions in those conditions. Compare with a position-neutral geometry branch on exactly the same inputs. Retain the existing three-point minimum and positive lower bounds against the two controls on fresh buildings before claiming an improvement. Do not reuse these twelve as a new independent test.

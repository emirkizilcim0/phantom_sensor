# V6 localization in unseen buildings

16 December 2026 · Simulation · One transmitter, one mobile receiver, three 10 s stops

[Open the offline replay](replay.html) · [Experimental simulation model](simulation_v6.pt) · [Reproduction and interface](REPRODUCTION.md)

**The main localization test failed.** Adding CSI to the robot's map and geometry reduced the median error by 3 cm. The interval includes zero. On eight other buildings a learned search-region selector substantially increased the share within 2 m but worsened large errors. The model with no Wi-Fi achieved essentially the same hit rate. There is no reliable evidence here that Wi-Fi improves 2-D localization in new rooms.

## What changed

- The robot's middle stop defines the origin. The vector from the first to third stop defines forward, and a 90° counterclockwise rotation defines left. This removes the planner's choice of which side faces the hidden area. We transformed the labels, stops, transmitter and online LiDAR grids together. World radio paths stayed in place. The new pipeline corrects 17 of the first 36 frames and 3 of the 8 additional frames. Earlier experiments retain their original conventions.
- Reflection pairs make each spatial training batch equally weighted left and right. Longitudinal reflection reverses the listen sequence as an augmentation. The pure CSI regressor uses a balanced sampler, since a transverse mirror with identical radio data would otherwise assign contradictory targets. All original test locations are retained. Primary metrics weight each side equally and each trial equally within a side. This controls aggregate imbalance. Some individual rooms contain positions on only one side.
- We trained a 24 × 24 spatial distribution over a 14.4 m square from location labels. We froze the context model and trained a separate network to adjust each cell's score from three radio observations. Within-room paired supervision encourages different scores for different positions. We compared the V6 encoder with a smaller network sharing filters across subcarriers, each with and without ±6 dB response randomization during training. Evaluation uses the original response. Two seeds per model, validation-only checkpoint selection and no test-time fitting.
- Every trial assumes one hidden person. This is conditional localization. It does not measure presence recall, false alarms or a deployed tracking pipeline. No empty-room reference, full floor plan or target list is supplied during inference. Context assumes transmitter coordinates are available. The simulator uses the static channel internally. The map comes from simulated LiDAR up to the third stop.

## Data and separation

| Partition | Rooms | Source groups | Eligible sites | Left / right | Trials |
|---|---:|---:|---:|---:|---:|
| Training | 14 | 11 | 406 | 175 / 231 | 9,744 |
| Validation | 8 | 7 | 246 | 178 / 68 | 2,214 |
| Primary new buildings | 8 | 8 | 251 | 120 / 131 | 2,259 |
| Earlier GPU-B benchmark | 6 | 4 | 173 | 84 / 89 | 1,557 |
| New region comparison | 8 | 8 | 230 | 162 / 68 | 2,070 |

An audit found no source group shared between partitions. Grouping uses S3DIS area or procedural building. The 16 fresh buildings are procedural development environments, unseen by these models. The first eight already had room plans and causal grids but received new radio paths. The other eight received new grids and paths. Prior research may have used development layouts. The earlier six benchmark rooms were separately withheld from training and remain a repeat comparison. Sealed confirmation environments were excluded.

We verified swept clearance and invisibility at simulated 5.5 Hz LiDAR scans, using the 32 cm horizontal envelope of the prior familiar-room study. The displacement cap is 6 cm. Each test site has three draws each of breathing, sway and small shifts, with randomized yaw and receiver noise. No walking was tested. Simulated SNR of 15–30 dB is an assumption. The H4-PO torso approximation still has unresolved plate and smoothness discrepancies. These findings are specific to the simulator.

## Primary test

The [protocol](PROTOCOL.md) selected the map-plus-geometry context model (3.454 m validation median) and shared-filter fusion (3.434 m). The following numbers are side-balanced. Other variants are reported for transparency and did not replace the validation choice.

| New buildings | Median error | P90 | Within 1 m | Within 2 m | Correct transverse side |
|---|---:|---:|---:|---:|---:|
| Predict middle stop | 4.066 m | 5.632 m | 0.0% | 4.1% | 50.0% |
| Online map | 4.000 m | 5.787 m | 0.4% | 7.0% | 64.9% |
| Geometry | 3.872 m | 5.803 m | 0.0% | 2.5% | 60.3% |
| **Map and geometry** | **3.984 m** | **5.854 m** | **0.4%** | **6.6%** | **64.9%** |
| V6 CSI alone | 4.564 m | 7.467 m | 4.9% | 13.9% | 42.8% |
| **Shared-filter fusion** | **3.953 m** | **5.846 m** | **0.8%** | **7.0%** | **66.0%** |
| Shared filters with gain augmentation | 3.929 m | 5.860 m | 0.8% | 7.0% | 67.1% |
| V6 fusion | 4.001 m | 5.845 m | 0.1% | 6.6% | 64.9% |
| V6 fusion with gain augmentation | 3.984 m | 5.845 m | 0.4% | 6.5% | 64.9% |
| Selected fusion, swapped CSI | 3.970 m | 5.848 m | 0.7% | 6.9% | 65.1% |
| Selected fusion, body removed | 3.994 m | 5.845 m | 0.0% | 7.3% | 64.9% |

**Decision.** The median gain was +0.031 m against the selected context, with a paired 95% interval from −0.053 to +0.077 m. The target was at least +0.30 m and a positive lower limit. Geometry alone happened to outperform fusion by 0.081 m on this split. Swaps moved the estimate toward the donor 59.2% of the time against the 60% requirement, with a median shift of only 5 cm. Body-off performance was slightly worse, satisfying only that check. The unweighted fusion median was 3.976 m. The earlier six-room benchmark gave 3.769 m with fusion vs 3.735 m for context, a gain of −0.034 m (−0.058 to +0.103 m).

Breathing, sway and small shifts reached 3.976, 3.954 and 3.924 m respectively against 3.984 m for context. The trend is small. Error was asymmetric, with left-side median 3.15 m and right-side median 4.52 m. Side-specific distributions differed by building. The [supplementary direction model](SECONDARY.md) increased raw along-route direction accuracy from 48.2% to 55.6%, while mean absolute along-route error rose from 2.31 to 2.34 m and side-balanced 2-D median rose to 4.001 m.

The familiar-room median from the previous study cannot serve as a baseline here. Both the room set and the coordinate convention changed. The original familiar-room task remains a separate reference.

## Why try a region selector?

In the first test the predicted point lay a median of 0.89 m from the route centre. The person was 4.07 m from it. Averaging possible positions on opposite sides can yield a location near the visible corridor. That explains a failure mode of this point estimate. It does not establish that the model knows which side contains the person.

We wrote a [separate protocol](REGION_PROTOCOL.md) before training the output head, then tested eight additional buildings. A convolutional head learns from ground-truth positions to score whether a 2 m search radius around a cell contains the person. It was trained exclusively with the original 406 training sites and selected by validation loss. Both CSI and no-CSI inputs use the same trained head. The decoded point is the centre of the highest scoring cell. The circle in the replay illustrates the scoring radius. The score is uncalibrated.

| Additional eight buildings | Median | P90 | Within 1 m | Within 2 m |
|---|---:|---:|---:|---:|
| Average of fusion distribution | 3.35 m | 5.26 m | 0.0% | 7.2% |
| Learned region with Wi-Fi | 5.02 m | 8.04 m | 7.0% | 27.9% |
| Learned region without Wi-Fi | 5.04 m | 8.05 m | 8.5% | 28.5% |
| Learned region with swapped Wi-Fi | 4.88 m | 8.02 m | 6.4% | 28.6% |

The within-2 m increase from changing how we choose a point was **+20.7 percentage points** (95% interval +8.8 to +35.4). The contribution from Wi-Fi was **−0.6 points** (−2.2 to +1.9). The raw trial hit rate increased from 5.4% to 20.7%, with the raw median increasing from 3.56 to 5.59 m. Under the learned fusion selector, 10.2% of left-side trials and 45.6% of right-side trials landed within 2 m. One entire building had no successes. The better hit rate comes with substantially larger misses. No architecture is recommended for deployment.

All intervals resample whole source groups in pairs 4,000 times. The independent unit count is far smaller than the number of trials. The intervals do not account for another training run, architectural selection, multiple exploratory comparisons or simulator error. The region experiment is a follow-up prompted by the primary outcome and does not reverse it.

## Decision for the capstone

Retain the region experiment as a simulation demonstration of how different localization objectives change behavior. Use the replay's no-Wi-Fi control and the missed trials in the presentation. Do not attribute the region gain to Wi-Fi. A useful next question is whether a **second, genuinely different view** reduces the risk of choosing the wrong region. With the same hardware, compare equal-time routes that produce distinct views of the hidden area, and require a matched improvement over the same navigation and map inputs without CSI. Keep pose diversity and the number of observations separate. No further run was started.

[Audit](audit.json) · [Primary results](scores.json) · [Region results](region_scores.json) · [GPU ledger](gpu.jsonl) · [Previous familiar-room study](../v6_next_familiar_2026-12-16/README.md)

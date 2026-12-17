# Through-wall sensing · Results through E2-0

**15 December 2026 · Kiroshi Optics · Development experiments**

[All 63 reports, plans and verdicts](CATALOGUE.md) · [Review notes](REVIEW.md) · [Comparison CSV](comparison.csv) · [Checkpoint index](checkpoint_index.csv) · [Source inventory](sources.json)

**Protocol update after E2-0.** The [revised ESP32 pilot guide](protocol_update/e2_0/REAL_ESP32_PILOT_GUIDE.md) and [full protocol](protocol_update/e2_0/REAL_ESP32_FULL_VALIDATION.md) use the route frame and revise the empty trials and recording checks. The [11 synthetic checks](protocol_update/e2_pilots/qc_regression_tests.json) all matched their expected outcomes. The source headers say 16 December, although the [copies were captured](protocol_update/sources.json) on 15 December in Istanbul. The original versions remain in the catalogue. No physical trial results are included.

**The strongest result was presence detection in simulation.** The B3c Wi-Fi model detected 511 of 540 occupied missions and raised 9 false alarms in 144 empty missions. Across unfamiliar room groups, none of the tested models showed a reliable location gain from natural simulated Wi-Fi measurements.

## What the project measured

The simulator recorded channel state information (CSI) at three stops, each lasting 10 seconds. The robot took about 39 seconds including travel. A person qualified as never seen only if no LiDAR scan detected them during the simulated route. The primary position test asked whether the person was ahead of or behind the middle stop along the direction of travel.

| Stage | Evidence | Decision |
| --- | --- | --- |
| [Geometry audit](sources/v6/phase1_geometry_audit/report.md) and [wall correction](sources/v6/phase2_simulator/report.md) | Closed wall boxes charged attenuation at both faces. The replacement uses wall centre lines. | Keep corrected geometry for subsequent tests. |
| [Observability](sources/v6/phase3_observability/report.md) and [convergence](sources/v6/phase3_observability/preflight_report.md) | Windows with no detectable person effect fell from 37/60 to 1/60 in the diagnostic comparison. | E1 used configuration E, depth 10, one million rays and 0.1 s segments. The wood-box body remained a limitation. |
| [E1 Stage 1](sources/v6/e1/STAGE1_REPORT.md) | Ahead/behind accuracy was 50.8% with CSI and 51.0% with shuffled CSI. | Failed the prespecified test on 252 pairs in 56 clusters. |
| [E1.5](sources/v6/e1_5/E1_5_DECISION_REPORT.md) | Dynamic normalization helped a model learn a deliberately added cue at 99.4%. Natural impaired CSI yielded 50.6%. | Keep B3c as the experimental presence baseline. Localization remains open. |
| [E2 research](sources/v6/e2_research/E2_DECISION_REPORT.md) | The [RuView audit](sources/v6/e2_research/RUVIEW_TECHNICAL_AUDIT.md) distinguished body keypoints from map coordinates. | Test earlier access to robot and transmitter positions. |
| [E2-0](sources/v6/e2_0/E2_0_DECISION_REPORT.md) | Model B learned the planted interaction at 82.3%. It scored 49.8% on clean natural CSI. | No architecture reached the 60% natural accuracy criterion. |

## Presence per simulated mission

| Model | Recall | Actual false alarms | Evaluation |
| --- | ---: | ---: | --- |
| Wi-Fi v4 | 70.93% | 6.94% | Earlier reference, maximum over short windows |
| Wi-Fi v5e | 84.63% | 5.56% | Earlier reference, maximum over short windows |
| E1 Wi-Fi only | 90.37% | 8.33% | Eight simulated noise draws and two model seeds averaged |
| E1.5 B3c | **94.63%** | **6.25%** | One noise draw over all three stops |

Each fold used its own validation threshold. The earlier models used different training data and aggregation. These numbers describe operating points and do not establish a controlled upgrade. The simulated empty rooms lacked moving distractions. [Exact measurements](sources/v6/e1_5/evaluation.json) · [B3c verification](sources/v6/e2_0/preflight/b3c_verification.json)

## Two-dimensional localization

| Study and model | Median error | Within 1 m | Within 2 m |
| --- | ---: | ---: | ---: |
| E1 map only | 2.27 m | 16% | 39% |
| E1 map and CSI | 2.23 m | 17% | 41% |
| E1.5 map only | 2.35 m | 17% | 41% |
| E1.5 dedicated heatmap with CSI | 2.65 m | 16% | 31% |

The tables use the highest-scoring heatmap cell across 540 occupied missions. E1's median improvement over the map was 0.04 m with a 95% interval from −0.24 to +0.30 m. A midpoint guess could land within 2 m of both members of every mirrored pair. E2-0 evaluated the binary task only. [E1 results](sources/v6/e1/stage1_results/evaluation.json) · [Position geometry](sources/v6/e2_research/target_geometry_diagnostic.json)

## What was saved

The [installation record](sources/installed_system.json) identifies local multi-person v4 and Wi-Fi v4. All seven installed checkpoint hashes matched the [14 December baseline](../pre_e1_2026-12-14/baseline.json). Physical robot deployment was not inspected. E2-0 saved 60 experimental checkpoint files. The [index](checkpoint_index.csv) records their original locations and hashes. B3c saved predictions only.

The archive contains byte-for-byte copies of 159 reports and supporting files. The [inventory](sources.json) maps each copy to its original project path. Model binaries, raw renders, interrupted training traces and unfinished pilots are outside this collection. The [next experiments](sources/v6/e2_0/NEXT_LOCALIZATION_DECISION.md) and [real ESP32 protocol](sources/v6/e2_0/REAL_ESP32_PILOT_GUIDE.md) were proposals at this cutoff.

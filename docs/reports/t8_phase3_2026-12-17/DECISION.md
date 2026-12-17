# Transfer 08 · Phase 3 decision

17 December 2026 · Simulated hidden walkers · Development buildings only

**Keep the current Pygame system.** A four-second Wi-Fi observation helps classify whether a walking person is near the fixed transmitter. The new model did not improve the first choice among three search regions. Reliable left/right discrimination and continuous through-wall tracking remain open questions.

[Rules and amendments](RULES.md) · [Verification](htx_verify.json) · [Distance supervision](htx_aux.json) · [Error diagnostics](diagnostics.json) · [Results by building](building_results.csv)

## What the radio can distinguish

The data comprise 163 hidden walking missions in 16 development buildings. Each mission has a single receiver position and one registered transmitter. Each of four folds holds out entire buildings for the downstream model. The CNN uses the final 400 packets at 100 Hz. Each fold combines three training seeds. The independent confirmation buildings remain unopened. These results describe a simplified simulator with assumed noise and a nonrotating body. They do not establish hardware performance.

| Development task | Result | Interpretation |
| --- | ---: | --- |
| Assign two known endpoints to two walks | 68.0% | Better than shuffled CSI at 47.7%. The planted control reached 81.8%. |
| Decide which side of the radio link | 37.6% | Failed. The planted control reached 93.4%. |
| Left of the robot's heading | 44.9% | Below the strongest control at 48.1%. |
| Ahead of the robot | 62.8% | Shuffled CSI reached 71.4%. |
| Within 3.5 m of the robot | 60.3% | Gain over geometry included zero. |
| Within 3.5 m of the transmitter | **66.0%** | Passed the frozen secondary development rule. |

The binary tasks use balanced accuracy. The near/far decision excludes 17 walks ending within 0.30 m of the 3.5 m boundary. The classifier got **26/52 near** and **77/94 far** cases right. A separate CPU replication matched the saved balanced accuracy exactly. Averaging within the 13 buildings containing both classes gave 70.5% (building-bootstrap 95% interval 61.8–79.2%). This diagnostic weights each eligible building equally.

The strongest predefined near/far control was scan-only at 47.69%. The other controls scored 45.54% with geometry, 46.42% with scan and transmitter context, 47.61% with shuffled CSI and 46.42% with an empty channel. The planted control reached 97.87%. The 18.27-point advantage over scan-only had a paired 95% building-bootstrap interval of +7.20 to +30.01 points. The pre-specified one-sided bootstrap tail fraction was 0.0008 against the first Holm threshold of 0.0125. Only this target cleared the correction across the four secondary targets.

Shuffling transmitter coordinates still gave 64.16%. This separate diagnostic shuffled context across partitions and was excluded from the frozen baseline set. It does not demonstrate that the network learned physical ranging. A movement-related amplitude effect could correlate with distance in these layouts. Confirmation should vary transmitter location within each new layout.

![Near/far controls and within-building results](fig4_controls.png)

## Does the cue improve localization?

The primary task asks whether the **first** proposed centre lies within 2 m of the final person position. The metric equally weights the two sides of the robot heading. Five-bin supervision adds a training target for distance from the transmitter. At prediction time the network has the scan candidates, registered transmitter and Wi-Fi amplitude. It has no measured target distance, hidden floor plan or empty-room reference. The simulation uses its own background to generate noise.

| Three-region method | Side-balanced hit rate |
| --- | ---: |
| Existing T4 candidate order | **19.61%** |
| Same neural ranker without Wi-Fi | 19.54% |
| Wi-Fi without auxiliary training | 15.33% |
| Wi-Fi with binary near/far training | 16.56% |
| Wi-Fi with five-bin training, primary | **19.58%** |
| Wi-Fi with continuous distance training | 17.19% |
| Five-bin model with shuffled Wi-Fi | 18.87% |

Five bins helped the neural ranker relative to training it without the extra target (+4.24 points, 95% interval +0.55 to +9.61). The gain relative to the best existing option was **−0.04 points** (−5.43 to +5.71). The required gain was at least five points with a positive lower bound. In unweighted counts the two methods each got 32/163 walks right. The learned model corrected eight misses and introduced eight others.

### Why the result matters

- Only 63/163 walks had any candidate within 2 m of the target. The side-balanced upper bound was 38.59%. Even perfect ordering cannot rescue the other 100 walks.
- There was a suitable candidate for 32/52 near cases but only 21/94 far cases. The classifier's stronger class has much worse candidate coverage.
- Only 45/163 walks had a covering candidate and centres on both sides of the near/far threshold. This describes the candidate geometry. A 2 m region can straddle that threshold.
- The five-bin scorer preferred “none” on 130/163 walks. The predeclared metric forces a first choice by ignoring the “none” output. It cannot be interpreted as end-to-end detection or a calibrated decision to abstain.

## Dense search shows a possible benefit

The exploratory 24 × 24 grid offered at least one cell within 2 m on every walk. The following table uses the same side-balanced first-choice metric. Median distance and average score mass within 2 m use all 163 walks with equal weight.

| Grid method | First choice within 2 m | Median error | Mean mass within 2 m |
| --- | ---: | ---: | ---: |
| Original grid order | 13.55% | 4.76 m | — |
| Map-only network | 13.32% | 6.01 m | 12.00% |
| Wi-Fi without auxiliary training | 18.54% | 4.75 m | 17.16% |
| Wi-Fi with binary near/far training | **21.66%** | 4.41 m | 17.80% |
| Wi-Fi with five-bin training | 20.43% | **4.31 m** | 17.92% |
| Wi-Fi with continuous distance training | 21.59% | 4.43 m | 17.45% |
| Binary near/far with shuffled Wi-Fi | 12.13% | 5.74 m | 12.31% |

The near/far model had 35 hits. Its 90th percentile error was 9.93 m. Compared with map-only it rescued 25 walks and lost 12. The side-balanced gain was **+8.34 points** (95% interval −0.51 to +16.69). Against shuffled Wi-Fi it gained +9.53 points (+0.50 to +18.81). These two exploratory intervals use 5,000 paired building resamples without adjustment for trying multiple variants. Against Wi-Fi without the extra distance target, the gain was +3.13 points (−1.64 to +8.83).

The upstream T6 density model had already trained on all 16 development layouts. Building holdout applies only to the downstream ranker here. The same limitation affects the earlier [ten-peak comparison](rawloc.json), which reached 18.4% against 14.0% with map-only. Neither experiment establishes transfer to new buildings.

![First-choice distance errors for the two candidate sets](fig6_error.png)

The examples below use the first walk from each of the first three buildings in sorted order. Colour reflects relative cell scores after excluding the “none” output. Scores across panels have separate colour scales. The maps show how a wrong peak can dominate even when the person is inside a plausible region.

![Examples from the five-bin model](fig7_heatmaps.png)

## Next experiment

Prioritize the proposal generator. Train it separately inside each development fold, including every learned map prior. Measure how often at least one of three proposed regions covers the person, especially beyond 3.8 m from the transmitter. Keep the same search area and three-region budget. Then compare the same proposals with map-only, natural Wi-Fi and shuffled Wi-Fi, varying transmitter placement within buildings. Evaluate first-choice accuracy and missed detections separately. Keep confirmation buildings sealed until a development comparison passes its predeclared rule.

## Reproduction and scope

The [GPU ledger](gpu.jsonl) closed successfully at 2,791.8 of 4,500 seconds, including 770.4 seconds after the restart. The summary script verified all 20 per-model first-choice scores and both prior scores against the stored per-mission data.

The prior shutdown snapshot is in `slam_out/v6_next/transfer_08_phase3/shutdown_snapshot`. The saved H result was retained. The other three secondary targets ran on CPU in parallel with three threads per target. Zeroed controls bypassed the masked encoder. Each target saved predictions for resumption. Earlier five GPU summaries lacked per-mission scores, so all twenty comparisons were rerun as one complete set. Small differences in the GPU repetitions are retained in the archived and current results. All comparisons here use the complete set.

From the project root, the scripts in `simulation/v6next` are `t8p3_htx.py resume` for verification, `t8p3_resume_audit.py` for the replication, and `t8p3_summary.py` for figures. Run with Python and the existing Phase 2 caches on D. The GPU study used `t8p3_htx.py aux --gpu` and is already complete. Reuse its saved predictions. No additional GPU run is required to rebuild this report. Preserve the ledger and keep different protocols in separate directories.

No new presence, funnel or multi-person results are claimed. There were no empty missions for measuring deployed false alarms in this occupied-only study. The previous system, installed weights, reserved buildings and robot software were left unchanged.

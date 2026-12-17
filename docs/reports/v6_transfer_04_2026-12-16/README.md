# Transfer 04 · Can Wi-Fi choose between three hidden regions?

16 December 2026 · Simulation study · 28 new procedural buildings · 869 hidden sites · 6,952 trials

[Explore successes and failures](replay.html) · [Method and reproduction](METHOD.md) · [Trained models and predictions](../../../slam_out/v6_next/transfer_04/) · [Inference code](../../../simulation/v6next/t4_predict.py)

**Decision.** The placement model passed its rule. The network learned some spatial information from simulated Wi-Fi in unseen buildings, especially during small movements. It missed the acceptance rule for replacing the map's first choice. Use the three proposed areas as search suggestions and keep Wi-Fi ranking experimental.

## First choice on unseen buildings

The robot listened for 10 s at each of five stops. It had a single mobile receiver, one transmitter and no prior map or empty reference. Every test trial contained one person who was never seen by LiDAR. The main outcome was a first guess strictly within 2 m of the nominal person location. To limit side imbalance, rates give the two sides of the route equal weight. The prior model and the new models were all evaluated on these same buildings.

| Method | First guess within 2 m | Median error | P90 error | Within 1 m |
|---|---:|---:|---:|---:|
| Transfer 03 map, previous centres | 37.04% | 2.88 m | 7.05 m | 12.49% |
| Transfer 04 map, improved centres | 37.43% | 2.80 m | 6.98 m | 13.02% |
| **Transfer 04 map with Wi-Fi** | **37.75%** | **2.76 m** | **6.88 m** | **13.33%** |
| Same fusion, Wi-Fi shuffled within room and motion | 36.32% | — | — | — |
| Same fusion, simulated body contribution removed | 34.99% | 2.94 m | 7.07 m | 12.41% |
| Wi-Fi score only, using the same map proposals | 25.27% | 4.08 m | 7.09 m | 9.17% |
| Same fusion, alternative B3 breathing | 36.98% | 2.82 m | 6.94 m | 13.05% |
| Same fusion, 35 dB sensitivity check | 37.23% | 2.82 m | 6.90 m | 13.20% |
| Artificial location signal, separate model | 53.74% | 1.88 m | 5.76 m | 21.50% |

The 95% intervals below use 4,000 paired whole-building resamples. The full model beat shuffled observations by **1.43 percentage points** (0.28 to 2.62) and body-removed observations by 2.76 points (0.19 to 5.76). Relative to the improved map alone, the gain was **0.32 points** (−1.42 to +2.25). Shuffling can hurt a model that relies on radio. Beating that control establishes a different result from beating a competent map prediction. The registered requirement was at least three points above both map and shuffled, with both lower bounds positive. It failed.

**What the counts mean.** The ranker changed the first choice in 839 of 6,952 trials. It rescued 203 misses and reversed 186 successes. In 450 cases it changed which centre was tried without changing the outcome. That leaves 17 additional successes before side weighting. Where a correct proposal existed, the side-balanced first-choice rate rose from 56.38% to 56.93%.

## What the network actually learned

For a diagnostic, take two observations from the same room and motion class. Each has exactly one correct search circle and those circles differ. Compare the neural scores for the correct matching with the exchanged matching. This gives the network two observations and constrains the possible answers. It is easier than choosing one of three on an independent mission. The 42,704 overlapping comparisons share observations. Statistics average the within-building rates over 28 buildings.

| Signal | Correct matching | 95% interval |
|---|---:|---:|
| Simulated natural CSI | **61.60%** | 56.81–66.12% |
| Body response removed | 49.93% | 48.26–51.72% |
| Other person's site substituted with matched motion and noise | 50.78% | 49.43–52.07% |
| Alternative B3 respiration | 58.57% | 54.79–62.25% |
| Higher SNR, 35 dB | 61.89% | 56.74–66.72% |
| Artificial location signal | 98.52% | 97.26–99.52% |

The planted control passed its 70% rule. The natural paired result, near-chance controls and improvement over shuffled radio support a modest spatial signal for this simulator. **61.60% is a matching score.** It cannot be reported as the single-mission localization rate or as a real-world result.

### Movement and stillness

| Person condition | Matching | First guess with Wi-Fi within 2 m | Gain over map in points, with 95% interval |
|---|---:|---:|---:|
| Breathing | 62.49% | 38.63% | +1.20 (−0.57 to +3.29) |
| Breathing with sway | 65.43% | 38.26% | +0.83 (−0.97 to +3.05) |
| Small lean | 66.86% | 39.05% | +1.62 (−0.38 to +4.27) |
| Perfectly still | 51.61% | 35.07% | −2.36 (−6.24 to +1.09) |

Across the three nonstatic conditions the gain was 1.22 points (−0.49 to +3.37). Observed differences in first-choice success remain uncertain. No walking trials were evaluated.

## Physical validity of the three proposed centres

The previous and new placement networks saw the same causal LiDAR maps. Predictions were compared with the simulator floor only for the retrospective audit. A proposed centre may be on floor, have enough space for the body and still be visible to the robot.

| Across 84 centres | Transfer 03 | Transfer 04 | Change in points, with 95% interval |
|---|---:|---:|---:|
| On usable floor | 56/84 (66.7%) | **66/84 (78.6%)** | +11.9 (+3.6 to +20.2) |
| Space for a 32 cm envelope | 37/84 (44.0%) | **44/84 (52.4%)** | +8.3 (+1.2 to +15.5) |
| Enough space and hidden at every scan | 36/84 (42.9%) | 38/84 (45.2%) | +2.4 (−6.0 to +10.7) |

The fraction on floor by original map rank was 89.3%, 82.1% and 64.3%. Three-circle coverage decreased from 67.61% to 65.93%, a change of −1.68 points (−4.13 to +0.53). The floor improvement passed the rule allowing up to five points of lost coverage. A stricter exploratory check required the covering centre itself to be clear and hidden. That coverage went from 46.20% to 45.18%. First-choice success with Wi-Fi under this stricter requirement was 29.06%. The circles are suggestions for a search operator. Their centres can be unsafe or impossible as waypoints.

## Diagnostic models and follow-up

- **Channel comparison.** Before viewing test scores, two more pairs of models were trained on CPU, using either amplitude features or features computed from complex CSI. Amplitude alone matched 60.17% of pairs and achieved 36.89% first-choice hits (own shuffle 36.91%). Complex features alone matched 54.75% and achieved 36.58% (own shuffle 36.77%). The combined model performed best. Complex features include amplitude, so this comparison cannot establish how much phase alone contributes.
- **Motion gate.** After the primary test, a small network was trained on the original training rooms to reduce radio influence when movement is weak. Validation motion AUC was 0.990, but first-choice hits changed from 49.05% without gating to 48.74% with it. The comparison used side-balanced rates. The earlier 45.90% map and 48.32% fusion validation rates were unweighted. The gate failed its validation screen and was never evaluated on another test set.
- **Verification.** Independent code recovered all key primary rates from saved choices. A CPU predictor reproduced 140 sampled fused choices and the positions in all 28 buildings. Replay controls were checked in Edge. The experimental GPU ledger records 1,162.8 seconds in total. Floor and ablation models were trained on CPU.

## Recommendation for the capstone

Show how the robot reconstructs the map, suggests search regions and sometimes changes its first guess after listening. Use the replay's help and harm filters together. Report single-mission accuracy separately from two-observation matching. The next research priority is learning when a centre can actually remain hidden and comparing independent measurements at different stops. Avoid claiming reliable coordinates, a fully autonomous search policy, improved presence detection or real ESP32 performance.

The study stayed simulation-only. No installation, live configuration changes, production training or sealed confirmation evaluation took place.

## Files

[Full scores](../../../slam_out/v6_next/transfer_04/scores.json) · [Independent checks](../../../slam_out/v6_next/transfer_04/verification.json) · [Motion intervals](../../../slam_out/v6_next/transfer_04/motion_intervals.json) · [Floor selection](../../../slam_out/v6_next/transfer_04/floor_selection.json) · [Ranker selection](../../../slam_out/v6_next/transfer_04/rank_selection.json) · [Channel comparison](../../../slam_out/v6_next/transfer_04/ABLATION.md) · [Motion gate](../../../slam_out/v6_next/transfer_04/gate_validation.json)

The natural ranker uses natural_411.pt and natural_740.pt with gain 0.5. The new placement models are ground_317.pt and ground_589.pt with weight 0.45, used alongside the original Transfer 03 search ensemble. The diagnostic and follow-up models are saved separately. The planted signal must remain excluded from demos of natural Wi-Fi accuracy.

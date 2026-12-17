# Walking behind walls in the interactive robot simulator

17 December 2026 · Transfer 06 · simulation only

**Decision.** Keep the trained multi-person system for counts, visible localization, identities and motion history. Add a separate walking alert, three search areas and a learned density map for the sector display. No evidence supports using Wi-Fi to choose among those areas. The results support a search aid. Precise through-wall localization remains unresolved.

## Run the simulation

From the project root, run `python slam/robot_rx_pygame.py`. W/A/S/D move and turn. Stop and wait for 400 simulated packets. A new 4 s amplitude window arrives every 0.5 s thereafter. M expands the model scores and T hides the ground truth. For the previous tracker alone run `python slam/robot_rx_pygame.py --classic`. The experimental T5 option and legacy single-person mode bypass the assistant.

[Example Pygame frame from the first training scene](pygame.png) · [Weight hashes](weights.json) · [Final metrics](test_final.json) · [Audit](audit.json)

- The normal tracker uses its original CSI embedding, scan cleaner, LiDAR detector, presence, localization, count fusion and ID models. Its independent localization peak is exposed before the count decision. The walking assistant receives only measured amplitude, cleaned returns, estimated pose, the registered transmitter and network outputs.
- A CPU-trained Wi-Fi ensemble processes each 400 × 52 amplitude window and the range of recent descriptors, bounded to nine updates at the current stop. The separate learned fusion comparator also receives the original networks' scores. On validation, adding either to the tracker gave equal detection coverage. The Wi-Fi-only head won the tie. The other head remains visible under M.
- The single-scan T4 model generates alternatives. A new convolutional network trained on 1,152 partial scans from 24 buildings estimates the distribution of hidden targets. The existing funnel renderer summarizes this density around the first estimate. The scan map never uses the simulator floor plan. The plan supplies training labels and offline clearance checks only.
- When an existing hidden track is eligible, its point remains first. Two alternatives come from scan proposals after dropping a redundant suggestion. An alert without a confirmed track shows three regions without adding a person or identity to the tracker. The original tracker keeps priority for multiple people, visible tracks and recent confirmed sightings. The assistant clears its history on driving or disconnect. The normal tracker retains its own memory.
- In the live report, `p_presence_net`, `localization_peak` and the original tracking fields remain separate. During valid listens, `walk.wifi`, `walk.fusion`, `walk.standalone_regions`, `walk.regions`, `walk.blocked` and `walk.active` expose component outputs and the combined display. Scores are uncalibrated. Circles are search suggestions for one person, never navigation waypoints.

## Test in unseen procedural buildings

24 training, 8 validation and 12 test layouts, each with a stationary receiver, one transmitter, six continuously walking hidden trials, one visible-control walk and three empty trials. Four simulated body slots match the default worker, with at most one active. The test has 72 hidden walks, 12 visible controls and 36 empty trials. Each of the nine checks from 4 to 8 s uses only available packets. The rolling summary weights each check equally. The 648 hidden checks overlap. Intervals use 5,000 paired draws over the 12 buildings. They do not account for training randomness.

| Rolling outcome | Original tracker | With assistance |
| --- | ---: | ---: |
| Hidden walk flagged | 44.3% | 50.5% |
| Empty stops with any alert | 0/36 | 0/36 |
| Visible controls flagged | 100% | 100% |
| Hidden, first estimate within 2 m including misses | 7.6% | 7.9% |
| Hidden, any displayed proposal within 2 m including misses | 7.6% for a single point | 19.8% for up to three |
| Hidden person inside displayed funnel including misses | 10.5% | 20.8% |

The paired change in detection was +6.2 percentage points (95% interval +2.2 to +10.6). At 8 s alone it was just 38/72 to 39/72. The first estimate gained 0.3 points across checks (interval 0.0 to +0.8) and was unchanged at 8 s. The sector gained 10.3 points (+3.5 to +19.3). All 314 assisted sectors hit the 150° width cap. Median area was 37.7 m² and conditional containment was 41.1%. Original sector areas were not retained. More coverage does not establish a more precise bearing. Only 46.5% of assisted centres passed a 0.30 m clearance check. A centre can be outside the surveyed floor or in a wall.

**Standalone results.** With no detection gate, the original localization peak had 5.95 m median error for hidden walks. The T4 first suggestion had 3.72 m and its nearest of three had 2.20 m. The latter requires knowing the answer to choose the closest circle. Within 2 m the corresponding rates were 15.7%, 21.9% and 43.1%. The first-choice change over the original peak has an interval spanning zero. Median visible-control error was 0.030 m in fixed-pose simulation. The original independent presence head at 0.5 gave 56.5% hidden recall with 8.0% empty-check false alarms. The independent walking alert gave 48.0% with none observed. The test is too small to infer a zero population false-alarm rate.

**Wi-Fi ranking.** A neural ranker saw the amplitude history and candidate and transmitter geometry. Validation selected scan ranking. On test the experimental ranker covered 24.5% within 2 m against 25.3% after swapping CSI among different walks in the same building. Paired difference −0.8 points (−4.1 to +2.4). T4 won the validation utility combining first hit, any hit and clearance. T3 and T6 beat it on some test metrics. We retained the validation choice. See [component selection](selection.json) and [spatial comparison](policy.json).

## Interference and limitations

Interference was investigated after the initial 12-building study. A small spectral classifier learned to withhold the extra alert during likely device interference. It never reads the simulator device switch. Its operating threshold used only the eight validation buildings. The tracker continues to work independently. The original clear-room combined scores were unchanged. [Before guard](test_integrated.json) · [Validation](interference_val.json) · [Exploratory repeat](interference_test.json).

On [six new buildings](interference_device.json), each recorded stream was replayed with four different simulated device types. The extra head's empty-check alerts fell from 28.4% to 0%. Hidden checks flagged under interference also fell from 46.7% to 3.2%. This is primarily abstention. Clear-room hidden checks flagged by that head went from 40.1% to 38.9%. These six buildings checked only the additional Wi-Fi branch, not the full tracker.

The Pygame worker uses its original simplified walls, body, noise and half-second radio segments at 200,000 rays and depth five. It internally traces an empty scene to generate noise. Neither the recorded calibration message nor an empty-room baseline enters the inference models. The worker restarts its random sequence per scene and trial order is randomized by building. Performance can depend on these simulation conventions. No real ESP32, sealed spaces, still targets, multi-person accuracy, or new S3DIS generalization were tested.

The numerical study replays stationary scans with fixed pose and simulated range noise. The audit found no leg hits across 13,500 scheduled hidden scans in all 50 layouts. Report-level visibility memory is reconstructed at the nine scoring times. Live SLAM and every-scan memory can differ, including false visible reports. A separate headless Pygame test exercised the SLAM path, recorded and live radio, nine updates, both truth views and clearing on movement. This single training-scene check verifies integration only.

## Reproduction

Scripts are in `simulation/v6next/`. For a fresh experiment, use a separate workspace copy without the generated `slam_out/v6_next/transfer_06` directory. Keep the existing original MP, T3 and T4 weights. Scripts preserve earlier results using exclusive writes. Run with Python in this order.

1. `t6_walk.py`, `t6_replay.py` and `t6_search.py` create renders, fixed-pose replays and a new single-scan network.
2. `t6_train.py` fits three supervised ensembles and `t6_select.py` compares T3, T4 and T6 using validation.
3. `t6_score.py test` records the clear-room comparison. `t6_walk.py --device-check` builds the six additional layouts.
4. `t6_interference.py --check` fits the extra interference detector and checks its transfer. `t6_score.py test --guard` records the final policy. `t6_audit.py` checks geometry, clearance and sector width.
5. `t6_checks.py` runs regression checks. `t6_smoke.py` replays recorded packets in Pygame. `t6_smoke.py --live` invokes Sionna on the GPU.

The operational weights and policy are local under `slam_out/v6_next/transfer_06/` and depend on the existing T3/T4 weights. Preserve these ignored files when moving machines. No live-robot code or installed checkpoint was replaced.

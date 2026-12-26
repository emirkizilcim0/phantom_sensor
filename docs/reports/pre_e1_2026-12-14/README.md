# Phantom Sensor | Model baseline before E1

14 December 2026  ·  Istanbul  ·  Historical results only

[PDF edition](model_baseline.pdf)  ·  [Exact results and checkpoint hashes](baseline.json)  ·  [Meeting brief](../../meeting_briefing.html)

## How well does the robot find people?

The local v4 system detected someone on 67.63% of occupied scans in simulation. It located 16.19% of currently hidden people within 2 m.

### The v4 and v5 fusion settings

| Six-condition mean | v4 installed | v5 trial | v5 minus v4 |
| --- | ---: | ---: | ---: |
| Occupied scans with a report | 67.63% | 59.95% | -7.68 pp |
| Empty scans with a false alarm | 15.40% | 8.81% | -6.59 pp |
| Scans with the correct person count | 54.00% | 51.00% | -3.01 pp |
| Hidden people matched within 2 m | 16.19% | 14.15% | -2.04 pp |

Each condition pools 27 simulated runs. Each condition has equal weight. Differences use percentage points (pp) before rounding. A person report can count toward presence even when the position is wrong.

The v5 trial changed the fusion bias from −0.7 to −0.3 while retaining Wi-Fi v4. It reduced false alarms and missed more occupied scans. The project kept v4.

### Localization by time since the last LiDAR sighting

Separate validation of the localization network alone, using 10,395 hidden person observations in clear air and light fog. Bars show the fraction placed within 1 m.

| Time since last LiDAR sighting | Within 1 m |
| --- | ---: |
| Under 2 s | 69.27% |
| 2 to under 10 s | 14.56% |
| 10 to under 30 s | 0.95% |
| 30 s or more, or never seen | 0.50% |

Across all four groups, 11.20% were within 1 m and 13.91% were within 2 m. The analysis scored the nearest reported peak at a threshold of 0.21. Missing reports counted as misses.

**Why the 0.50% result needs context**

The last group includes people last seen at least 30 seconds ago and people never seen. E1 isolates people hidden for the entire simulated mission. We cannot attribute a difference between these groups to a new model.

The full system combines Wi-Fi, LiDAR observations and tracking history. The chart isolates the localization network. The two evaluations used different mission sets and answer different questions.

*Evidence  01   /   installed_system.json, mp_v5/compare_v4_v5.json and eval_hidden.json*

## What changed with corrected CSI?

Wi-Fi v5e corrected the channel state information (CSI) layout. With added device interference on 3DO day 3, recall rose from 97.46% to 99.28% at 5% false alarms.

### Single-window Wi-Fi comparison

| Evaluation | Wi-Fi v4 | Wi-Fi v5 | Wi-Fi v5e |
| --- | ---: | ---: | ---: |
| Simulated unseen rooms · F1 | 0.5964 | 0.5851 | 0.5929 |
| Simulated unseen rooms · recall at 5% | 45.40% | 43.88% | 45.24% |
| Simulated + device · recall at 5% | 42.14% | 39.94% | 42.54% |
| 3DO day 3 · recall at 5% | 99.82% | 99.82% | 99.92% |
| 3DO day 3 + device · recall at 5% | 97.36% | 97.46% | 99.28% |
| 3DO day 3 + impaired link · recall at 5% | 99.22% | 99.07% | 99.82% |
| HALOC file 5 + device · recall | 96.40% | 98.56% | 98.56% |

F1 uses each checkpoint’s own threshold (0.52, 0.52 and 0.58). The 5% rows compare recall at a matched false-alarm operating point. HALOC file 5 has no empty windows, so its false-alarm rate cannot be estimated.

The 3DO and HALOC recordings are real. Device interference and link degradation were added during evaluation. These tests assess presence. They do not measure through-wall position accuracy.

**Which model should a future comparison use?**

Use Wi-Fi v5e as the research baseline and Wi-Fi v4 as the installed baseline. The simulated F1 gain over Wi-Fi v5 was 0.0078. Wi-Fi v4 remained ahead of v5e by 0.0035. The fusion v5 trial on page 1 is a separate experiment.

### What the earlier experiments established

**Two-window model**
At the same 5% false-alarm point, hidden still-person recall was 42.9% versus 48.1% for time-matched v5e. Only 0.18% of training samples had at least 9 s of history.

**Three states**
Wi-Fi v5e made confident decisions on 83.8% of stops and was correct on 66.6% of those. Occupied recall fell from 57.2% to 53.4%. The default system still uses v4.

**Three-stop test**
Presence recall reached 44.5% versus 33.5% at one location. Along-route accuracy was 50.7%, versus 50.0% for the map. The old wall geometry and overlapping rooms limit generalization.

**Multiple channels**
With equal packet counts, three-channel attention gained 2.1 points over the best single channel. The 95% interval ranged from −3.7 to +7.6 points.

*Evidence  02   /   csi_fix, two_window, three_state, spatial and multifrequency evaluations*

## What would count as progress?

At the time of this snapshot, E1 Stage 1 was still rendering. The final report should separate simulator sensitivity, detection of a person and the ability to locate that person in a new environment.

### Simulator check before training

| Diagnostic on 60 windows | Old walls, d5 | Corrected, d5 | Corrected, d10 |
| --- | ---: | ---: | ---: |
| No observable person effect | 37 / 60 | 11 / 60 | 1 / 60 |
| Spatial separation after noise | 34 / 60 | 46 / 60 | 58 / 60 |

The same 12 development links contributed five windows each to the 200,000-ray sweep. Spatial separation means the two positions produced distinguishable signals within a scene (d′ > 1). It does not measure how often a model predicts the right position. Depth d counts permitted propagation interactions.

### E1 Stage 1 protocol

One moving receiver listens at three sequential stops for 10 s each. The model uses a known transmitter position and an online LiDAR map, without a prior floor plan or an empty-room recording. The simulator uses centre-line walls, depth 10, one million rays, 0.1 s segments and a provisional wood-box body.

The development set has 540 occupied and 144 empty missions. All 118,436 audited occupied-mission scans recorded zero person returns. For 200 of 252 pairs the mission begins at the first stop, without a simulated approach. The guarantee covers the recorded mission only.

**Primary outcome   /   Ahead or behind the centre stop**

Use 252 complete pairs in 56 groups. Require at least 60% balanced accuracy, at least 5 points above the stronger of map-only and shuffled CSI, and a positive lower 95% bound on the gain. An interval half-width over 10 points is inconclusive. Both positions are on the same side of the route.

### Evidence to carry into the final report

**Presence**
Set thresholds using empty validation missions. Report test recall with the observed false-alarm rate. Also compare recall at matched false-alarm rates.

**2D localization**
Compare median and 90th-percentile error, within 1 m and 2 m, and both coordinate errors against map-only and shuffled CSI. Include the pose control and pair-swap test.

**Generalization**
Report S3DIS and procedural results separately with group-level intervals. Reserve real through-wall claims for measurements in unseen physical spaces.

To claim a gain over v4 or v5e, evaluate both systems on the same missions with the same sensor inputs and listening time. If that comparison is unavailable, report the historical numbers separately.

*Evidence  03   /   v6 Phase 3 observability report, E1 design through amendment A3, manifests and folds*

## Reuse for the final comparison

Keep this dated snapshot intact. Save the verified E1 verdict and final measurements as a separate report. Use the [frozen design](../../../slam_out/v6/e1/E1_design_frozen.md) for acceptance rules. Confirm complete fold coverage for each compared seed and report any missing controls. A change over v4 or v5e requires the same mission set, sensors, information, time budget and scoring. Otherwise describe the historical result separately.

The archive is local and excluded from Git. It preserves 14 checkpoint files and 39 supporting files under `slam_out/report_snapshots/pre_e1_2026-12-14/` with their project-relative paths. [baseline.json](baseline.json) lists full SHA-256 hashes, exact values and metric definitions. The saved weights represent the local project configuration. Physical robot installation was not checked.

### Checkpoint index

| Role | Original project file | SHA-256 prefix |
| --- | --- | --- |
| installed/scan_cleaner | `slam_out/scan_cleaner.pt` | `c11701d2969ac27d` |
| installed/detector | `slam_out/det_smoke/lidar_person.pt` | `d2919f640b9d6169` |
| installed/wifi_v4 | `slam_out/csi_presence_free_v4.pt` | `3a9c45074b4dd506` |
| installed/presence | `slam_out/presence_mp.pt` | `dda5cb6f1ee52d67` |
| installed/localization | `slam_out/localization_mp.pt` | `6237dc356de43aa9` |
| installed/fusion_v4 | `slam_out/fusion_mp.pt` | `0f2a336c710054ee` |
| installed/id_link | `slam_out/id_link_installed.pt` | `2f3d3586cc1f55de` |
| candidate/fusion_v5 | `slam_out/mp_v5/fusion_mp.pt` | `7f6270bcbacf9dc8` |
| candidate/wifi_v5 | `slam_out/step2/csi_presence_free_v5.pt` | `6637f5dee301b80c` |
| candidate/wifi_v5e | `slam_out/csi_fix/csi_presence_free_v5e.pt` | `47a792a0b055e6e8` |
| candidate/two_window | `slam_out/two_window/csi_two_window.pt` | `fbfa5a0bbbbb9aad` |
| step2/presence | `slam_out/step2/presence_mp.pt` | `1d3b25d014696161` |
| step2/localization | `slam_out/step2/localization_mp.pt` | `ebec1c2be60d0beb` |
| step2/fusion | `slam_out/step2/fusion_mp.pt` | `ecef9a77686e9e7d` |

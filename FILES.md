# What every file does (12 December 2026)

One line per file, grouped by whether today's system uses it. **Nothing has been deleted.** The last column says
what I would do with it; files marked *archive* could move to an `archive/` folder (git keeps their history
either way). "Needed by" notes mark old-looking files that current code still imports, so they must stay.

Not in git (ignored): `slam_out/` (results, trained models, reports) and `datasets/` (a link to
`D:\Capstone Project Datasets\kiroshi_optics_datasets`: simulated missions, building maps).

## 1. The current system: what runs on the robot and in the simulator

| File | What it does | Keep? |
|---|---|---|
| `slam/robot_rx_pygame.py` | The drivable simulator window: map, answer panel, plots, Wi-Fi rings, funnel; `--demo`, `--area`, `--condition` | keep |
| `slam/robot_rx_interactive.py` | Simulator core: robot motion, people, LiDAR in smoke/fog, Sionna Wi-Fi worker, listening pauses | keep |
| `slam/robot_live.py` | The same system on the real robot: live run from RPLIDAR + ESP32, recording, replay, format check | keep |
| `slam/person_fusion_mp.py` | Run-time chain of the installed system: scan cleaner -> SLAM -> detector -> Wi-Fi -> presence, localization, fusion -> answer + funnel | keep |
| `slam/scan_matching_slam.py` | The robot's own map and position (classical SLAM, not AI) | keep |
| `slam/demo_scenario.py` | The scripted presentation story for `--demo` | keep |
| `slam/active_sensing.py` | "G" key: plans a stop whose Wi-Fi zone covers the uncertain area | keep |
| `models/multi_person_nets.py` | Presence, localization and fusion networks: definitions, training, loading | keep |
| `models/multi_frames.py` | Turns missions into network inputs (map layers + Wi-Fi values) and labels; LiDAR builds | keep |
| `models/csi_presence_free.py` | The Wi-Fi network (reference-free, frequency bands): definition, training, testing | keep |
| `models/scan_cleaner.py` | The scan-cleaner network (removes smoke / fog / glare returns) | keep |
| `models/scan_cleaner_data.py` | Training data for the scan cleaner (NumPy only) | keep |
| `models/lidar_person_detector.py` | DR-SPAAM person detector on the LiDAR scan | keep |
| `models/detector_smoke.py` | Retrains the detector on smoke / fog scans (made the installed detector) | keep |
| `models/id_link.py` | Learned identity linker (same person as a moment ago?) | keep |
| `models/funnel.py` | Funnel to a hidden person: direction, width, near/far from the localization heatmap | keep |
| `models/tracking_common.py` | Shared map/grid helpers, map layers (link line, link distance), mission lists | keep |
| `models/tracking_common_names.py` | Mission names per split (train / validation / test) | keep |
| `models/csi_datasets.py` | Loader for the real 3DO recordings; **needed by** `csi_presence_free.py` | keep |
| `models/train_physics_3do.py` | Old 3DO trainer; its `read_sequence` is **needed by** `csi_presence_free.py` (3DO windows) | keep |
| `simulation/s3dis_robot_mission.py` | Mission generator: building, robot route, people, LiDAR scans, Sionna Wi-Fi (`--micro-motion`, `--walk-out`, `--pause-s`) | keep |
| `simulation/lidar_conditions.py` | What smoke, fog, glass, sun, dirt do to LiDAR scans (simulator side only) | keep |
| `simulation/robot_testing/sionna_robot_experiment.py` | Sionna scene and ray-tracing helpers used by the generator and simulator | keep |
| `simulation/s3dis_maps.py` | Builds the 2D building maps from the S3DIS point clouds | keep |
| `simulation/procedural_building.py` | Generated floor plans (extra training buildings) | keep |

## 2. Training, testing and studies for the current system

| File | What it does | Keep? |
|---|---|---|
| `models/eval_mp.py` | Final test on unseen rooms (found, false alarms, counts, hidden placement) | keep |
| `models/compare_mp.py` | Compares two systems run by run on the same unseen test runs | keep |
| `models/compare_validation.py` | Compares fusion networks on validation at their deployed setting | keep |
| `models/fusion_sweep.py` | Trains many fusion variants on saved features; ensembles; worst-weather selection | keep |
| `models/eval_wifi.py` | The Wi-Fi network alone: simulated unseen rooms + real 3DO / HALOC | keep |
| `models/presence_hidden_eval.py` | Wi-Fi-led presence when only hidden people are there (step 2 rule) | keep |
| `models/eval_hidden.py` | Hidden-person placement by time since last seen | keep |
| `models/funnel_study.py` | Tests funnels (fixed, dynamic) against simple rules | keep |
| `models/evidence_area_study.py` | Tested evidence-based "hidden person is here" areas (result: not useful) | keep (documents a result) |
| `models/wifi_distance.py` | Tested how well one link tells distance from the link | keep (documents a result) |
| `models/active_sensing_study.py` | Offline study: where should the robot stop for Wi-Fi | keep |
| `simulation/robot_testing/directional_study.py` | Tested a turning directional antenna in simulation (result: no-go) | keep (documents a result) |
| `simulation/robot_testing/directional_verdict.py` | Applies the directional study's rule | keep (documents a result) |
| `slam/test_listen_pauses.py` | Measures "nobody" delay after people leave, with / without listening pauses | keep |
| `slam/realtime_check.py` | Time per scan / per Wi-Fi decision on the CPU | keep |
| `slam/eval_active_sensing.py` | Compares robot stop behaviours for finding hidden people | keep |
| `scripts/multi_person/step2_missions.py` | Generates the step-2 missions (small/medium areas, laptop behind walls) | keep |
| `scripts/multi_person/step2_chain.sh` | Step 2, unattended: builds -> Wi-Fi v5 -> retraining -> tests | keep |
| `scripts/multi_person/small_rooms.py` | Generated the 27 small-room missions | keep |
| `scripts/multi_person/small_rooms_build.py` | LiDAR builds of the small-room missions | keep |
| `scripts/multi_person/v3_chain.sh` | The chain that made v3 (7 Dec) | keep (record) |
| `scripts/multi_person/memory_watchdog.ps1` | Warns when memory runs low during long jobs | keep |
| `scripts/multi_person/make_multi_jobs.py` | Job list of the multi-person missions (6 Dec) | keep |
| `scripts/multi_person/render_multi.py` | Renders the multi-person missions with several workers | keep |
| `scripts/multi_person/day_chain.sh`, `early_eval.sh`, `t1_builds.sh`, `test_builds.sh`, `v2_chain.sh`, `v2_test.sh` | Chains of the 6-7 Dec rounds (v1, rejected round 2) | archive |
| `scripts/run_robot_rx_pipeline.ps1` | Old one-click run of the single-person pipeline (29 Nov) | archive |

## 3. The earlier single-person system (kept: `--system installed`, and still imported)

| File | What it does | Keep? |
|---|---|---|
| `slam/person_fusion.py` | Single-person run-time chain; **imported by** `robot_rx_interactive.py` (constants) | keep |
| `models/human_presence_net.py` | Single-person presence network; **imported by** `multi_person_nets.py` (weight transfer) | keep (needed) |
| `models/human_localization_net.py` | Single-person localization network; **imported by** `multi_person_nets.py` | keep (needed) |
| `models/presence_vote.py` | Single-person vote of the two networks | keep (needed) |
| `models/post_filter.py` | Single-person ensemble + tracking filter | keep (needed) |
| `models/robot_link_presence.py` | Old Wi-Fi features; **imported by** `tracking_common.py` | keep (needed) |
| `slam/robot_rx_slam.py` | Mission replay of the single-person system; **imported by** `models/multi_frames.py` (current builds) and `tracking_common.py` | keep (needed) |
| `models/benchmark.py`, `benchmark_devices.py`, `benchmark_unseen.py`, `diagnose.py` | Single-person benchmarks (29 Nov - 6 Dec) | archive after checking imports |
| `models/final_gate.py`, `post_gate.py`, `drop_gate.py`, `ablation.py` | Single-person keep-the-best gates and sensor ablation (5-6 Dec) | archive after checking imports |

## 4. Early experiments (October - November): fixed devices, 3DO room models, test-time adaptation

These belong to the pipeline before the robot carried the receiver (fixed Tx / Rx, empty-room references,
room fingerprints). The current system does not use them, except where noted in section 1.

| File | What it does | Keep? |
|---|---|---|
| `models/train_localization.py`, `test_localization.py` | 3DO room localizer (`localization_3do*.pt`) and its test | archive |
| `models/human_detector.py`, `human_presence.py`, `presence_fusion.py` | 3DO presence detector, its live wrapper, fusion with the localizer | archive |
| `models/train_human_detection.py`, `evaluate_human_detection.py` | Trains / tests the 3DO presence detector | archive |
| `models/train_presence_3do.py`, `train_physics_presence.py`, `train_physics_csi.py` | Physics-feature presence / XY models (empty-room reference) | archive |
| `models/train_dat_offline.py`, `train_tta_student.py` | Domain-adaptive training and test-time-adaptation students | archive |
| `models/domain_presence.py`, `domain_localizer.py`, `evaluate_domain_presence_3do.py` | Multi-receiver unseen-room detector / localizer (4 fixed receivers) | archive |
| `models/transfer_room_detector.py`, `transfer_room_localizer.py`, `room_calibration.py`, `robot_survey_calibration.py` | Room-adapted pipeline (needs a survey of the room) | archive |
| `models/train_robot_grid_localizer.py` | Adapted the cell scorer to a robot receiver (24 Nov) | archive |
| `models/csi_mlp.py`, `numpy_mlp.py`, `csi_signal_extractor.py` | Network building blocks of the early models | archive (with the above) |
| `simulation/csi_sim.py`, `sim_dataset.py`, `human_trajectory.py`, `simulate_human_on_s3dis.py` | Early physics CSI simulator and data generators | archive |
| `simulation/sionna_common.py`, `sionna_test_experiment.py`, `export_sionna_to_xml.py`, `diagnose_signal.py` | Early Sionna walking-room datasets and checks | archive |
| `simulation/generate_room_suite.py`, `unseen_room_replay.py`, `generate_lidar_simulation.py` | Multi-room suite, replay, first LiDAR simulation | archive |
| `simulation/robot_testing/` (all except `sionna_robot_experiment.py`, `directional_*`) | Robot-vs-human room experiments, TTA replays, band classifier, room B/C tests | archive |
| `slam/lidar_slam.py`, `simulate_online_tta.py`, `simulate_sionna_slam.py` | First SLAM + CSI demo, TTA replay, Sionna replay | archive |
| `configuration/*.py` (7 files) | Dataset inspection and 3DO / Sionna comparison scripts | archive |
| `scripts/run_unseen_room_pipeline.ps1` | One-click run of the 4-receiver pipeline | archive |

## 5. Other files

| File | What it is | Keep? |
|---|---|---|
| `README.md` | Project overview, how to run, results | keep |
| `FILES.md` | This list | keep |
| `docs/REAL_HARDWARE_PLAN.md` | First real-robot test plan | keep |
| `docs/ROBOT_RX_SLAM_GUIDE.md` | Guide to the simulator and pipeline | keep |
| `docs/UNSEEN_ROOM_SYSTEM_GUIDE.md` | Guide to the old 4-receiver pipeline | archive |
| `docs/meeting_briefing.html`, `.pdf` | 30 Nov meeting brief | keep (record) |
| `requirements.txt`, `.gitignore` | Python packages; ignored folders | keep |
| `calibration/room_c.npz` | Empty-room calibration of an early test room | archive |
| `human_detector*.pt`, `localization_3do*.pt`, `localization_sionna_dat.pt` (root, not in git) | Early 3DO / Sionna checkpoints | archive |
| `localization_test.png`, `imgui.ini` (root) | Old test plot; GUI window settings | delete / ignore |

**Before archiving anything:** I would run a check that the simulator, the live pipeline and the training /
test tools still start, since some old files are imported in places that are easy to miss (marked "needed" above).

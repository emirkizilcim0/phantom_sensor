> **This project is completed for the SE4009 Software Engineering Capstone Design I course at Muğla Sıtkı Koçman University under the supervision of Assoc. Prof. Dr. Selim Yılmaz.**

![Phantom Sensor: Map-free Mobile Wi-Fi CSI and LiDAR Human Search and Location Detection](docs/assets/phantom_banner.png)

# Phantom Sensor

**Map-free Mobile Wi-Fi CSI and LiDAR Human Search and Location Detection**

A search robot with a 2-D LiDAR and one Wi-Fi receiver that finds people in smoke, fog and unfamiliar buildings,
including people hidden behind walls. Every decision about people is made by trained neural networks; physics
lives only in the simulator. **Semester 1 results and what was learned:
[final summary (20 Dec 2026)](docs/reports/final_summary_2026-12-20/README.md).**

## Run the simulator

```powershell
python -B slam/robot_rx_pygame.py
```

<p align="center"><img src="docs/assets/phantom_loading.gif" width="720" alt="Phantom Sensor loading screen"></p>

The loading screen runs while the models load and the radio simulation (Sionna ray tracing) starts.
The mark's two orbits turn, and its pupil is a live Wi-Fi icon. Press any key to enter once the radio link is ready.

![Lunar showing a single funnel in the simulator](docs/assets/simulator_t26.png)

* **Default models.** The tracker is multi-person v4 (seven networks). The hidden-walker search is
  **Orbit (T12, F3)**: stop and listen for 4 s, and its three numbered 2 m search circles appear. It keeps
  evidence from up to three stops, so drive about a metre and listen again. Circle 1 is the main estimate.
  **Lunar (T26, F5)** shows a heatmap search area (purple) with a "look first" core (pink) after three stops.
* **Keys.** W/A/S/D drive. Stop to listen. H rotates the view, +/− zooms and Space pauses. T shows or hides
  the truth, M opens the model signals and V is presentation mode. C changes smoke or fog and 0–4 sets
  people on the field. The map starts dim. **B** toggles the brighter palette. Hover over a model to see its shortcut and version.

| Key | Search model | How it works | `--search-model` |
|---|---|---|---|
| F1 | Pulse (T10) | Uses one 4 s listen | `t10` |
| F2 | Echo (T11) | Combines windows over up to 8 s | `temporal` |
| F3 | Orbit (T12), default | Uses evidence across stops | `mobile` |
| F4 | Origin (T06) | Runs the original search | `default` |
| F5 | Lunar (T26) | Heatmap search area after three stops | `t26` |

* **Header mark.** The Wi-Fi icon in its pupil pulses while the robot listens. The Wi-Fi presence score controls the brightness.
* **Performance.** F9 toggles FPS, simulation speed, drawing time and the share of wall time spent
  processing sensor updates. See the [Windows preview and performance notes](docs/reports/ui_smooth/README.md).
* **Options.** `--search-model default` starts with the original search. `--on-field 3 --come-and-go
  --condition smoke_medium` gives a harder scene. `--demo` runs the scripted presentation story.

| Model signals (M) | Two tracked people, one funnel each |
|---|---|
| ![Signals page](docs/assets/simulator_signals.png) | ![Two tracks](docs/assets/simulator_tracks.png) |

The artwork is drawn in code (`slam/phantom_theme.py`, `slam/optic_iris.py` and `slam/phantom_mark.py`). Regenerate it with
`python -B scripts/brand/render_assets.py` (banner, logo, GIFs). Run
`python -B scripts/brand/render_screenshots.py` for the display fixtures and regression test.
The Lunar example uses one recorded listen and two simulated earlier stops. The two-track screenshot uses simulated track outputs.

<p align="center"><img src="docs/assets/phantom_eye.gif" width="360" alt="Phantom Sensor mark, animated"></p>

## Multi-person system (December 2026, current default)

A robot with a 2D LiDAR and an ESP32 Wi-Fi receiver finds **several people** (up to 4 counted), says whether each is
**visible or hidden** (LoS / NLoS) and **where** they are, in **smoke, fog and other harsh conditions**, with no prior
knowledge of the building. Every decision is a trained network; physics lives only in the simulator.
Full results: the 6 and 7 December sections of the progress report (`slam_out/report_2026-12-05.html`) and the day
log `slam_out/day_plan_2026-12-06.md`.

### Run it

```powershell
python slam/robot_rx_pygame.py                                          # 1 person on the field (4 available)
python slam/robot_rx_pygame.py --on-field 3 --come-and-go --condition smoke_medium
python slam/robot_rx_pygame.py --system installed --on-field 2          # the earlier single-person system
```

Keys: W/S drive, A/D turn (release all keys: the robot stands still and Wi-Fi senses), 0-4 people on the field,
R people come and go on their own, P everyone away/back, C LiDAR condition (clear, fog, medium smoke, dense smoke,
stress mix), F device near the link, T truth, M all models, H heading-up, +/- zoom, Esc quit.

### The models (7 small networks, 0.63 M parameters; 65 ms per scan on CPU with SLAM included; a scan arrives every 182 ms)

Installed version: **v4** (7 Dec 2026 evening: v3's smoke-trained detector plus a better-trained fusion network;
details, costs and the one-line way back to v3 in `slam_out/installed_system.json`). Its LiDAR builds
live in `D:/kiroshi_cache/mp_det2` (the defaults of `models/multi_frames.py`); the 6 Dec version (v1) and its builds
(`D:/kiroshi_cache/mp`) are kept in `slam_out/best_2026-12-06/multi_v1`.

| Model | Job | Code | Checkpoint |
|---|---|---|---|
| Scan cleaner | removes fake LiDAR returns (smoke, sun, dirt, mirror ghosts) before SLAM | `models/scan_cleaner.py` | `slam_out/scan_cleaner.pt` |
| Person detector (DR-SPAAM), smoke-trained | leg-shaped objects in the cleaned scan | `models/lidar_person_detector.py`, `models/detector_smoke.py` | `slam_out/det_smoke/lidar_person.pt` |
| Wi-Fi network v4 | P(someone moving near the Tx-robot link) while the robot stands still | `models/csi_presence_free.py` | `slam_out/csi_presence_free_v4.pt` |
| Presence network | how many people, how many visible / hidden | `models/multi_person_nets.py` | `slam_out/presence_mp.pt` |
| Localization network | heatmap with one peak per person, visibility, where each was one scan ago | `models/multi_person_nets.py` | `slam_out/localization_mp.pt` |
| Fusion network | final head count from both networks + Wi-Fi + scan quality | `models/multi_person_nets.py`, `models/fusion_sweep.py` | `slam_out/fusion_mp.pt` |
| ID linker | same person as a moment ago or not (keeps ID numbers) | `models/id_link.py` | `slam_out/id_link_installed.pt` |

Run time: `slam/person_fusion_mp.py` (`MultiPersonFusion`). SLAM (`slam/scan_matching_slam.py`) is classical
infrastructure fed with cleaned scans.

**The models the app uses are in git**: the seven tracker networks above and the five search models (F1–F5).
Older and experimental models, datasets, videos and presentations are not (see `.gitignore`). The floor plan
`datasets/lidar_scans/s3edis_maps/Area_1.npz` comes from S3DIS and must be added separately. Older model backups:
`slam_out/best_2026-12-06/`, `slam_out/best_2026-12-07/` and `D:\Capstone Project Datasets\kiroshi_backup\`.

### On the real robot

```powershell
python slam/robot_live.py live --lidar COM3 --csi COM4 --tx 4.0 1.5 --view --record sessions/test1   # Tx: 4 m ahead, 1.5 m left of the start
python slam/robot_live.py check sessions/test1                                                    # rates and formats
python slam/robot_live.py replay sessions/test1                                                   # run a recording again
```

First-test plan (sensor checks, six test runs, fog-machine safety, fine-tuning on real data): `docs/REAL_HARDWARE_PLAN.md`.

### Train and test (from the project root; heavy steps take hours)

```powershell
python -m simulation.s3dis_robot_mission --people 3 --out datasets/robot_rx/my_mission.npz   # a mission (Sionna)
python -m models.scan_cleaner_data; python -m models.scan_cleaner train                       # scan cleaner
python -m models.multi_frames build --set train --procs 2                                     # LiDAR builds (also validation,
python -m models.multi_frames build --set test_rooms --procs 2 --raw                          #  test_area6, test_procedural)
python -m models.csi_presence_free train --checkpoint slam_out/csi_presence_free_v4.pt         # Wi-Fi (env: KIROSHI_CSI_MULTI=1,
python -m models.eval_wifi --choose                                                           #  KIROSHI_CSI_HALOC=1, KIROSHI_BAD_WIFI=0.3)
python -m models.multi_person_nets train-presence --steps 3000
python -m models.multi_person_nets train-localization --steps 4000 --lr 6e-4
python -m models.multi_person_nets train-fusion --steps 3000 --fusion-missions 95 --fusion-length 400 --select deployed --feature-cache D:/kiroshi_cache/fusion_feats_v3.pkl
python -m models.fusion_sweep                                                                 # 24 fusion variants in ~12 min on saved features
python -m models.id_link data; python -m models.id_link train; python -m models.id_link evaluate
python -m models.eval_mp run; python -m models.eval_mp report                                 # unseen-room test -> slam_out/eval_mp.md
python -m models.eval_wifi                                                                    # Wi-Fi alone on unseen data
```

The scripts that ran the 6 December pipeline are in `scripts/multi_person/` (renders, builds, training chain,
memory watchdog). **Memory:** this laptop has a small paging file; run at most one training process next to one
build worker, keep builds CPU-only next to training (`KIROSHI_BUILD_GPU=0`), and run
`scripts/multi_person/memory_watchdog.ps1` during long jobs.

### Unseen-room results (27 missions never used for training or choosing)

| | Earlier single-person system | Multi-person v1 (6 Dec) | v3 (7 Dec) | v4 (7 Dec evening, installed) |
|---|---|---|---|---|
| All missions, clear: someone found / false alarms | - | 64% / 10% | 68% / 11% | 73% / 13% |
| All missions, clear: head count exact | - | 54% | 59% | 60% |
| All missions, clear: hidden people placed within 3 m | - | 21% | 24% | 28% |
| One person, clear: found / false alarms | 60% / 13% | 64% / 12% | 72% / 15% | 72% / 15% |
| Light fog: false alarms (one person) | 31% | 9% | 11% | 13% |
| Medium smoke: false alarms (one person) | 98% (smoke read as a person) | 14% | 22% | 16% |
| Medium smoke: visible people found | - | 71% | 80% | 81% |
| Dense smoke: someone found / false alarms (all missions) | - | 43% / 7% | 49% / 9% | 61% / 21% |
| 2-4 people: visible people found | 73% | 90% | 92% | 92% |
| SLAM error in dense smoke | 4.83 m without the scan cleaner | 0.15 m | 0.15 m | 0.15 m |

v4 was installed by a rule written before its unseen test (`slam_out/mp_v4/gate_rule.txt`, result
`slam_out/mp_v4/gate.txt`, run by run comparison `slam_out/mp_v4/compare.log`): it finds and counts more people in
5 of 6 conditions, at the price of more false alarms in 5 of 6 (precision 1-5 points lower).
A stricter setting of the same network ("cautious", `slam_out/mp_v5/fusion_mp.pt`, chosen so validation false
alarms stay <= 10% in every weather) halves false alarms on unseen rooms (mean 15% -> 9%, dense smoke 21% -> 11%) but
finds and counts only as many people as v3; it was not installed (`slam_out/mp_v5/gate.txt`). To use it:
`Copy-Item slam_out/mp_v5/fusion_mp.pt slam_out/fusion_mp.pt` (back: `slam_out/best_2026-12-07/v4/fusion_mp.pt`).

The smoke-trained detector alone, medium smoke: 55% of its detections are people (installed detector before: 7.5%).
Active-sensing study (`models/active_sensing_study.py`): AI-chosen stops would raise Wi-Fi catches of hidden people
from 54% to 60% (robot may move 3 m) or 66% (6 m).

Limits: hidden people are placed within 3 m only about 24-32% of the time (the LiDAR cannot see them and Wi-Fi
only senses while the robot stands still, mostly near the link); with one person, v3 raises false alarms in
medium smoke to 22% (v4: 16%); v4 raises false alarms in dense smoke to 21%; exact counts of 2-4 people are right
40-42% of the time in clear air; everything is simulated.

## Unseen-room pipeline (multi-link robot-aware detector, multi-link localizer, calibration)

**Full explanation of the models, probabilities, calibration, results and code:
[docs/UNSEEN_ROOM_SYSTEM_GUIDE.md](docs/UNSEEN_ROOM_SYSTEM_GUIDE.md).**

Run from the project root in PowerShell:

```powershell
# Everything: render 4-receiver rooms -> train -> benchmark -> 3DO day-3 check -> save calibration -> viewer
powershell -ExecutionPolicy Bypass -File .\scripts\run_unseen_room_pipeline.ps1 -Gui

# Viewer only (live 8 s empty-room calibration, motion-checked)
python -m simulation.robot_testing.evaluate_unseen_rooms --gui --pipeline pose_erm --data datasets/robot_test/room_c/test_seed_331.npz --speed 4 --grid-cell-m 1

# With robot-survey calibration (the robot's empty-room setup drive), and with a saved calibration file
python -m simulation.robot_testing.evaluate_unseen_rooms --gui --pipeline pose_erm_survey --data datasets/robot_test/room_c/test_seed_317.npz
python -m simulation.robot_testing.evaluate_unseen_rooms --gui --pipeline pose_erm_survey --data datasets/robot_test/room_c/test_seed_331.npz --calibration calibration/room_c.npz
```

Individual steps:

```powershell
python -m simulation.generate_room_suite                      # 24x2 source rooms, 4 held-out rooms, Rooms B/C; 4 receivers each
python -m simulation.generate_room_suite --robot-surveys      # robot setup drives for calibration step 2
python -m models.domain_presence                              # multi-link detector ensembles, CSI only
python -m models.domain_presence --robot-pose                 # same + the robot's SLAM pose per link (used by pose_*)
python -m models.domain_localizer                             # multi-link cell scorer + tracker tuning
python -m simulation.robot_testing.evaluate_unseen_rooms      # all pipelines on the unseen rooms
python -m models.evaluate_domain_presence_3do                 # measured ESP32 check (3DO day 3)
python -m models.room_calibration --data datasets/robot_test/room_c/test_seed_317.npz --out calibration/room_c.npz
python -m models.robot_survey_calibration --survey datasets/robot_test/robot_surveys/room_c_survey.npz --out calibration/room_c_detector.pt
```

Key results on unseen rooms with 4 receivers. Values in brackets are the original Room A system.

| Metric | `pose_erm` (zero-shot) | `pose_erm_survey` (+ robot drive) |
|---|---|---|
| Human recall | 100% (89%) | 99.3% |
| F1 | 0.977 (0.811) | 0.988 |
| Robot-only windows called human | 9.6% (61.5%) | 3.2% |
| 1 m cell, top-1 / top-3 | 10.6% / 25.2% (6.7% / 15.5%) | same |
| 2 m zone, top-1 / top-3 | 25.9% / 60.6% | same |

On measured 3DO day 3, `pose_erm` reaches F1 0.996 (0.931 for the earlier version).

Fine-grained localization from amplitude-only CSI remains the open problem. The guide lists what
was tried and why it was rejected.

## Robot-carried receiver: LiDAR SLAM + CSI, distance and LoS / NLoS

A fixed ESP32 Tx on a wall; the robot carries the LiDAR and an ESP32 Rx. On an S3DIS floor plan the
robot maps the building (scan-matching SLAM + wheel odometry). **Two recurrent neural networks decide**:

* the **human presence network**: nobody / person in LoS / person in NLoS;
* the **human localization network**: a heatmap of where the person is, also behind walls.

Their inputs come from a DR-SPAAM-style LiDAR network (after RWTHVision/2D_lidar_person_detection) and
the CSI models on the Tx -> robot link. The live map is drawn centred on the robot (robot at 0, 0).
**Full explanation and results: [docs/ROBOT_RX_SLAM_GUIDE.md](docs/ROBOT_RX_SLAM_GUIDE.md).**

```powershell
python slam/robot_rx_pygame.py                                                              # drive the robot yourself
powershell -ExecutionPolicy Bypass -File .\scripts\run_robot_rx_pipeline.ps1 -SkipRender -Gui   # train, replay, viewer
python slam/robot_rx_slam.py --mission datasets/robot_rx/area1_north_s3.npz                 # mission replay viewer
```

Held-out north mission, whole system:
* visible person reported as LoS 92%, distance error 1.4 cm;
* hidden person reported as NLoS 49% (hand-made pipelines: 22-31%);
* NLoS position error 1.29 m (median, when reported);
* weak point: a person is still reported 30% of the time when nobody is there.

The networks see 12 simulated missions in Area_1 and Area_5; one Area_5 window is kept for testing.

### Room-B single-room evaluator (previous pipeline)

The room-B evaluator can display a floor probability map:

```powershell
python .\simulation\robot_testing\evaluate_new_room.py --gui --pipeline calibrated --speed 4 --localization grid --grid-cell-m 1
python .\simulation\robot_testing\evaluate_new_room.py --out slam_out/room_b_grid_test --grid-cell-m 1
```

Its localizer already trains an MLP ensemble to predict a heatmap on 0.5 m
cells. The display aggregates these masses into 1 m regions by default and
highlights the most likely region. The benchmark reports top-1 and top-3 cell
accuracy over all human windows plus detection-and-correct-cell accuracy.
These masses are normalized model outputs; probability calibration has yet to
be measured. `--localization xy` restores the averaged coordinate display.

`Human (final)` in the room-B graph is the temporal fusion result. The
3DO-trained presence network and room-trained robot rejection network supply
scores, which are compared to their own validated thresholds. The weakest
evidence updates a two-state temporal filter. This final curve has no separate
learned weights. Room-B calibrated mode uses labeled surveys from room B to
train its robot detector and heatmap localizer. Its performance therefore
measures adaptation with a survey, while `--pipeline zero_shot` evaluates
the room-A models in room B.

## Physics-based CSI presence and localization

The physical model is a **forward channel model**. It predicts the radio channel
given a scene. Presence and position are inverse estimates from the observed CSI.

### Forward equations

> **What these formulas are for.** They describe the *simulator*: how a radio channel is produced from a scene.
> They make training and test data. The deployed networks learn from that data and use no formula in
> their decisions. The kernel-ridge pipeline below is the early (November) physics baseline, not the current
> networks.

For the simplified simulator in [simulation/csi_sim.py](simulation/csi_sim.py), let $p(t)$ be the person's
position, $d_0$ the direct Tx–Rx distance (at least 0.3 m in the code),
$d_1 = \lVert p(t) - \mathrm{Tx} \rVert$ and $d_2 = \lVert p(t) - \mathrm{Rx} \rVert$.
Let $L = d_1 + d_2$ and $\Delta L = L - d_0$ (the person's detour). Before hardware noise, gain and phase
offsets, the channel on subcarrier $k$ at time $t$ is

$$H_k(t) = A_0\, S(\Delta L)\, e^{-j 2\pi f_k d_0 / c} + \sum_m a_m\, e^{-j 2\pi f_k \tau_m} + A_h(t)\, e^{-j 2\pi f_k L / c + j\phi_h}$$

with the shadow factor and the reflection strength

$$S(\Delta L) = 1 - \beta\, e^{-(\Delta L)^2 / (2\sigma^2)}$$

$$A_h = \rho \cdot 10^{-N_h W / 20} \cdot \frac{d_0}{\max(d_1,\ 1\,\mathrm{m})\,\max(d_2,\ 1\,\mathrm{m})}$$

The three terms are the direct path, the static multipath of the room and the path reflected off the person.

| Symbol | Meaning |
|---|---|
| $\beta$ | Shadow depth: how much the direct path dips when the person stands on the line (0.5) |
| $\sigma$ | Excess-path width of that dip (0.12 m) |
| $\rho$ | Reflection strength of the person |
| $W$ | Wall attenuation, dB per crossing (6 dB) |
| $N_h$ | Wall crossings on the two legs Tx → person → Rx |
| $A_0$ | Direct-path amplitude, the same wall rule applied to the direct line |
| $a_m,\ \tau_m$ | Amplitude and delay of the static room paths |
| $f_k$ | Frequency of subcarrier $k$; $c$ is the speed of light |

When the scene is empty, $S = 1$ and the person term is absent.

Sionna uses a ray-traced path sum

$$H_k(t) = \sum_i a_i^{\mathrm{base}}\, e^{j 2\pi \nu_i t}\, e^{-j 2\pi f_k \tau_i}$$

where $f_k$ is the subcarrier offset, $\tau_i$ the path delay under the solver's delay convention, $\nu_i$ the
Doppler shift and $a_i^{\mathrm{base}}$ the complex baseband coefficient including carrier phase. Path delay
comes from path length. For one moving point scatterer with fixed Tx and Rx,
$\nu_h \approx -(f_c / c)\, \mathrm{d}L/\mathrm{d}t$. The ray tracer also accounts for scene geometry,
material interactions and antenna response
([Sionna RT path equations](https://nvlabs.github.io/sionna/rt/api/paths.html)).

### Training and evaluation

[models/train_physics_csi.py](models/train_physics_csi.py) uses both receive antennas. The supplied
datasets contain magnitude only, so it starts from

$$|H|^2 - |H_0|^2 = 2\,\mathrm{Re}\!\left(H_0^{*}\, \Delta H\right) + |\Delta H|^2, \qquad \Delta H = H - H_0$$

where $H_0$ is the empty-room reference and $\Delta H$ includes every change to the channel. For each antenna
and subcarrier the script measures the mean power change relative to the empty reference, packet-scale power
variation, and slower variation over blocks of 10 packets. The direct presence score is the RMS of the mean
and slow components combined. Its threshold is calibrated on source validation windows.

The learned detector and localizer use Gaussian kernel ridge regression with simulator presence and position
labels. For position, the model learns the coordinate along the Tx–Rx axis and the signed square root of
$\Delta L$; the sign identifies the side of the link. A constant $L$ defines an ellipse with foci at Tx and Rx,
semi-major axis $L/2$ and semi-minor axis $\sqrt{(L/2)^2 - (d_0/2)^2}$. The along-link coordinate selects
the cross-section of that ellipse. The script also reports a Cartesian regression with the same features and a
training-mean position baseline. Geometry, position and velocity from the person labels are excluded from the
CSI feature vector. Tx and Rx coordinates are known deployment metadata for encoding and decoding.

From the repository root with Python and NumPy installed:

~~~powershell
python -m models.train_physics_csi --transfer datasets/sionna_results/sionna_walk.npz
python -m models.train_physics_csi --train datasets/sionna_results/sionna_walk.npz --out slam_out/physics_csi_walk.npz
~~~

The default source consists of snapshots in the layout with an internal wall.
Snapshots are split by 0.5 m position tiles. Walking data is split by entire
sessions and scored on 200-packet windows of continuous presence or absence.
Transfer runs hold the model and both thresholds fixed and compare the original
empty reference with a reference from the target's separate empty session.

| Evaluation | Direct recall / false alarm | Learned recall / false alarm | Bistatic median / p90 error |
| --- | ---: | ---: | ---: |
| Held-out wall-layout snapshots, seed 0 | 56.1% / 10.0% | 48.0% / 5.0% | 1.75 m / 2.89 m |
| Transfer to walking, source reference | 100% / 100% | 0% / 0% | 1.62 m / 2.57 m |
| Transfer to walking, target empty reference | 97.1% / 0% | 51.0% / 0% | 2.02 m / 3.41 m |
| Walking, pooled across eight held-out sessions | 95.8% / 9.7% | 95.5% / 11.4% | 1.01 m / 1.77 m |

The pooled walking result uses seeds 0, 2, 3, 4, 7, 8, 14 and 16, with one
test session per seed and a different session for validation. The training-mean
position baseline was 1.20 m median and 1.83 m p90. Position errors in the table
cover every occupied window, including missed detections.

One bistatic distance gives an ellipse of possible positions. Magnitude-only
CSI mixes paths and drops absolute phase, so the learned estimates rely on
environment-dependent fingerprints. The transfer recordings change sensor
placement, wall configuration and recording style together. The results show
the value of empty-room calibration for presence in that test. Generalization
to other rooms and real hardware remains unmeasured.


## Train on measured 3DO CSI

The 3DO trainer learns presence and room-coordinate XY jointly. For each
subcarrier, let $A$ be measured CSI amplitude, let $A_0$ be the RMS
amplitude from the training empty-room recording, and put $r=A/A_0-1$.
The normalized power identity is

$$\frac{A^2}{A_0^2}-1=2r+r^2$$

The network gives the packet averages of $2r$ and $r^2$ independent
trainable weight matrices $\alpha$ and $\beta$. In the first hidden
layer it combines the standardized linear and quadratic feature blocks
with spectral shape and temporal variation:

$$h=\tanh(x_{\mathrm{linear}}\alpha+x_{\mathrm{quadratic}}\beta+x_{\mathrm{dynamics}}\gamma+b)$$

The output layer predicts a presence logit and XY. The training objective
uses class-balanced binary cross-entropy and a Huber position loss on
occupied windows with valid coordinates. These fitted matrices are effective
input weights. Estimating the simulator's physical reflection strength,
shadow depth and excess-path width separately would require a calibrated
propagation model with geometry and additional channel constraints.

~~~powershell
python -m models.train_physics_3do --data 'D:\Capstone Project Datasets\wifi_human_detection_datasets\3DO\3DO\3DO' --compare-day-calibration
~~~

The script uses the repository's recording-level 3DO split. Model selection
and both thresholds use day-1 validation recordings. The fixed-reference
test reports days 1, 2 and 3 separately. The optional calibration comparison
reserves each later day's b1 empty recording for calibration and evaluates
both references on the same remaining windows, with weights and thresholds
fixed. Test position errors include all occupied windows with valid labels.
If a cached CSI file has a different packet count from its labels, the
trainer reparses CSI and labels together from the original CSV.

The checkpoint defaults to slam_out/physics_3do.npz. Load it with
numpy.load and pass raw magnitude windows shaped [batch, 200, 52] to
predict_windows in [models/train_physics_3do.py](models/train_physics_3do.py).
The prediction function returns presence scores, boolean decisions and XY
in metres. The default reference is saved in the checkpoint. To supply a
new reference, compute it from a dedicated empty capture with empty_reference.

### Train directly on the physical presence score

The presence-only trainer keeps the direct physics score $s$ from the
Sionna experiment and learns $P(\mathrm{present}) = \mathrm{sigmoid}(\alpha(s-\mu)/\sigma+\beta)$
from presence labels.
The positive slope preserves the ranking of the physical score, and the
operating cutoff is selected on source validation data. These two fitted
scalars describe the classifier and are distinct from the weight matrices
in the joint 3DO localizer.

~~~powershell
python -m models.train_physics_presence --domain sionna --data datasets/sionna_results/synthetic_csi_dataset.npz --transfer datasets/sionna_results/sionna_walk.npz
python -m models.train_physics_presence --domain 3do --data 'D:\Capstone Project Datasets\wifi_human_detection_datasets\3DO\3DO\3DO'
~~~

The Sionna and 3DO checkpoints are fitted separately. The trainer keeps both
Sionna antenna spectra and uses the single 3DO spectrum. The target empty
reference changes only the power normalization. The classifier parameters
and cutoff stay fixed. The presence checkpoints use the same 200-packet window
and accept raw magnitudes shaped [window count, antenna count, 52, packet count].

## Distill the simulation teachers

The walking simulation in [slam/simulate_online_tta.py](slam/simulate_online_tta.py)
uses the calibrated detector and fingerprint localizer from
[simulation/sionna_common.py](simulation/sionna_common.py). The detector
measures the mean-spectrum difference from the empty background, temporal
coefficient of variation, and first-difference variation. It standardizes
each feature with the current room's empty-window statistics and thresholds
their maximum. The fingerprint teacher uses the last 100 packets' mean
spectrum relative to the empty spectrum. It predicts XY by inverse-distance
averaging of three neighbors from a labeled walk in the room.

The robot simulation in
[simulation/robot_testing/simulate_human_robot.py](simulation/robot_testing/simulate_human_robot.py)
uses a four-second spectral teacher. It checks a motor line and high-frequency
energy, then uses slower movement and a fitted robot-only versus both separator
to decide whether a human is present. Its location teacher uses a separate
seven-neighbor fingerprint survey.

~~~powershell
python -m models.train_tta_student --fp-sessions 3 --noise 0.065
python -m models.train_tta_student --scenario robot
~~~

The walking student learns a maximum over three affine responses to
standardized detector evidence and learns XY with an MLP fitted to fingerprint
pseudo-labels. With $f_i$ the detector features, $\mu_i,\sigma_i$ the
empty-room statistics and $\tau$ the teacher cutoff, define
$u_i=(f_i-\mu_i)/(\sigma_i\tau)$. The student learns
$P(\mathrm{present})=\mathrm{sigmoid}(\max_i(\alpha_i u_i+\beta_i))$
by matching the teacher's soft presence probabilities. The saved walking
checkpoint has $\alpha=(3.335,2.655,2.349)$ and
$\beta=(-3.333,-3.318,-3.313)$, in feature order. It fits only on the empty
calibration recording and the first three walking sessions.
The robot student learns the four spectral classes
and XY from two MLPs. Its teachers are calibrated on the fitting half of each
state block. Evaluation uses the remaining halves with a gap for the spectral
history. That test is within one simulated timeline.

To make the saved walking student drive presence and XY in the existing
simulation, pass its checkpoint as follows:

~~~powershell
python .\slam\simulate_online_tta.py --data datasets/sionna_results/sionna_walk.npz --human-ckpt human_detector_rba.pt --multitarget-ckpt localization_3do_rba.pt --adapt none --detector calib --presence-source detector --localizer fingerprint --fp-sessions 3 --noise 0.065 --student-ckpt slam_out/sionna_walk_student.pt
~~~

The original networks and teachers are available in that replay for
comparison. For independent inference, load `Student` from
[models/train_tta_student.py](models/train_tta_student.py) and use
`predict_windows` with adapted walking CSI shaped [batch, 200, 52], or
`predict_robot_history` with the most recent 400 raw packets at 100 Hz
from receiver 0. The trainer saves the two checkpoints as
`slam_out/sionna_walk_student.pt` and `slam_out/sionna_robot_student.pt`.

| Held-out evaluation | Predictor | Human recall | False alarms | Median XY error |
| --- | --- | ---: | ---: | ---: |
| Walking sessions 4–8, 975 windows | Calibrated and fingerprint teachers | 96.6% | 1.4% | 1.08 m |
| Walking sessions 4–8, 975 windows | Saved student | 96.6% | 1.4% | 0.98 m |
| Robot timeline, 912 windows | Spectral and fingerprint teachers | 98.9% | 0.6% | 1.11 m |
| Robot timeline, 912 windows | Saved student | 99.2% | 1.1% | 1.31 m |

Position errors above include all occupied windows. The robot student flagged
2.7% of robot-only windows as human. The simulator injects a 25 Hz vibration
when a robot is active, so its spectral separation is specific to this test
setup.

### Compare the saved robot student with the 3DO checkpoints

From the repository root:

~~~powershell
python .\simulation\robot_testing\simulate_human_robot.py --no-gui --student-ckpt slam_out/sionna_robot_student.pt --human-ckpt human_detector_rba.pt --multitarget-ckpt localization_3do_rba.pt --proof-csv slam_out/robot_student_proof.csv
~~~

The student is loaded from disk and predicts from each 400-packet raw CSI
history. The benchmark exports ground truth, teacher outputs, student
outputs and the frozen 3DO checkpoint outputs per held-out window. The
3DO baseline uses its saved detector threshold and its trained localization
frame aligned to the simulated Tx/Rx link. Median XY error includes all
occupied windows. The 3DO baseline is a transfer benchmark on simulated
robot data. It measures a different task from testing those checkpoints on
held-out measured 3DO recordings.

### Watch the robot model run

```powershell
python .\simulation\robot_testing\simulate_human_robot.py --speed 10
```

The default animation loads `slam_out/sionna_robot_student.pt` and replays
the complete CSI recording in order. At 1× speed it follows the recording's
100 Hz clock, with one prediction every 25 packets after a four-second
warm-up. Use `--speed 10` for a roughly 50-second walkthrough or
`--speed 1` for real-time playback. The recorded sequence is empty → human
→ robot → human + robot → empty. The model's class probabilities and
estimated human location drive the view. The green recorded human marker
is a visual reference. Use `--hide-truth` to hide it and the recorded state.
Robot presence is shown as a class because the recording stores human XY
only.

Pipeline:

1. `simulation/robot_testing/sionna_robot_experiment.py` generated
   `datasets/robot_test/sionna_robot.npz`. The supplied recording is ready
   to replay. Regenerating it requires Sionna RT and changes the dataset.
2. `python -m models.train_tta_student --scenario robot` trains and saves
   the detector and human localizer using the simulation teachers.
3. `simulate_human_robot.py` loads the saved checkpoint. The default replay
   uses the latest 400 CSI packets and the saved calibration; the teachers
   run only in the separate benchmark and legacy modes.
4. `--no-gui` processes the complete timeline and prints a confusion matrix.
   `--benchmark --proof-csv slam_out/robot_student_proof.csv` reproduces the
   held-out comparison. `--legacy-tta` opens the original teacher-driven demo.

The animation shows the entire recording, including the training portions and
state transitions. Use the held-out benchmark for performance claims.

## Measured 3DO to new Sionna room

Two fresh checkpoints are fitted on measured 3DO day 1. The supervised binary presence
variant keeps the MLP family and uses measured human/empty labels. CsiLocalizer
uses its presence and heatmap heads. Day 2 and day 3 stay out of training.
The old four-class Sionna checkpoint remains available for its original replay.

~~~powershell
$data = 'D:\Capstone Project Datasets\wifi_human_detection_datasets\3DO\3DO\3DO'
python -m models.train_presence_3do --data $data
python .\models\train_localization.py train --data $data --hard-negatives --train-days 1 --test-days 2 3 --grid 32 --stride 100 --eval-stride 250 --epochs 6 --batch 16 --max-steps 54 --no-baseline --out slam_out/localization_3do_transfer.pt
~~~

The supplied `datasets/robot_test/sionna_binary_transfer.npz` was ray-traced in a
new room with a moved link and a concrete partition. Its phases are Empty →
Human → Robot → Human → Empty. Robot-only windows count as no human and there
are no mixed periods or injected 25 Hz robot cues. Regenerate with Sionna RT
using `python -m simulation.robot_testing.sionna_binary_transfer_experiment`.

~~~powershell
python .\simulation\robot_testing\evaluate_3do_transfer.py
python .\simulation\robot_testing\evaluate_3do_transfer.py --gui --model combined --speed 4
python .\simulation\robot_testing\evaluate_3do_transfer.py --gui --model localization_3do --speed 4
~~~

The benchmark writes `slam_out/3do_sionna_combined/metrics.json` and
`predictions.csv`. It compares the source spectral reference with one
estimated from the first eight seconds of empty target CSI. Both models keep
their day-1 weights and thresholds fixed. CsiLocalizer uses the same
target-derived scalar gain in both conditions to put the CSI into the source
model's amplitude units. The scored windows exclude the calibration packets
and all histories spanning a transition. GUI playback includes transitions.
It shows recorded human XY in green, robot XY in blue, Tx in purple, Rx in
amber and the model's human estimate as an orange ring.

| Model | Empty reference | Accuracy | Recall | F1 | False alarms | Median XY |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Presence model trained on 3DO | Source | 46.0% | 100% | 0.630 | 100% | 7.28 m |
| Presence model trained on 3DO | Target | 79.8% | 100% | 0.820 | 37.4% | 1.80 m |
| CsiLocalizer trained on 3DO | Source | 46.0% | 100% | 0.630 | 100% | 2.59 m |
| CsiLocalizer trained on 3DO | Target | 70.0% | 51.0% | 0.610 | 13.9% | 2.35 m |

The test covers 213 windows from one sequence, including 98 human, 49
robot-only and 66 empty windows. The calibrated student flagged 43 robot-only
windows as human. XY errors cover all human windows and depend on the
coordinate alignment. The default source anchors assume a centered horizontal
7.2 m link using the documented 3DO separation. Pass measured source anchors
via `--source-tx` and `--source-rx` when available.
[3DO acquisition geometry](https://arxiv.org/html/2411.04224v1#S4.SS1)


### Combined supervised pipeline

The deployed presence network is trained directly against measured 3DO labels
by models/train_presence_3do.py. Its weights are the previously verified
supervised weights, saved under the clearer name slam_out/3do_presence.pt.
The legacy teacher–student trainer is separate. The combined replay uses the
supervised presence model to decide when to draw CsiLocalizer's heatmap-based
XY. Use --model agreement to require both presence heads to agree at their
own fixed validation thresholds. Agreement scores are decision scores.

| File in simulation/robot_testing | Purpose |
| --- | --- |
| evaluate_3do_transfer.py | Runs the supervised models and their combination, writes CSV/JSON, and opens the binary replay. |
| sionna_binary_transfer_experiment.py | Ray-traces the new room and writes separate empty, human and robot phases. |
| human_robot_trajectory.py | Generates simulated human and robot motion paths. |
| robot_student_replay.py | Contains the shared animated map and the older four-class replay. |
| robot_common.py | Loads robot CSI, applies preprocessing, and contains the legacy calibrated detector and fingerprint localizer. |
| band_filters.py | Extracts spectral features and implements the legacy spectral classifier. |
| diagnose_band.py | Diagnoses spectral bands and robot/human signal separation. |
| simulate_human_robot.py | Entry point for the earlier robot recording, its model replay and its legacy comparison. |
| safe_adaptation.py | Implements replay and bounded online updates for the legacy teacher–student mode. |
| robot_experiment.py | Generates the older simplified robot CSI experiment. |
| sionna_robot_experiment.py | Generates the older four-state Sionna recording. |

The transfer replay plots the raw human-presence probability from each active
network. The optional `--motor-guard` tests whether the latest CSI history has
a strong, narrow line in the 20–45 Hz band. It uses a fourth-order Butterworth
bandpass and sets its veto threshold from empty calibration and a fixed minimum
line concentration. The veto affects the map decision while the graph keeps the
original probabilities. Use the flag without `--gui` to save a separate guard
benchmark under `slam_out/3do_sionna_motor_guard`. This is an experimental
signal-processing guard for a specific motor signature.


## Room-adapted pipeline: robot rejection and localization

`evaluate_3do_transfer.py` now runs the `room_adapted` pipeline by default. It exists
because two things cannot come from the 3DO data alone:

* **Robot seen as human.** 3DO contains empty rooms and people, never a robot. A network
  trained on it learns "the channel is disturbed", which a robot also does. Target-room
  calibration fixed the empty room (0 false alarms) and left 43 of 49 robot-only windows
  flagged as human.
* **Localization.** A single link's CSI amplitude is a fingerprint of the room it was
  measured in. The 3DO localizer's 1.8–2.3 m median error in the new room equals always
  answering the middle of the walking area (1.8 m).

Both need labelled recordings of the room the system runs in. The five captures in
`datasets/robot_test/transfer_development` (80 s each: empty, human, robot-only, human,
empty, with human positions) are that survey. Recordings `sionna_binary_transfer.npz`
(seed 41) and `sionna_binary_room_holdout.npz` (seed 401) are never used for fitting.

| Stage | Fitted on | Input | Output |
| --- | --- | --- | --- |
| 3DO presence network, `slam_out/3do_presence.pt` (unchanged) | measured 3DO day 1 | last 4 s of CSI | P(something moves) |
| Room robot filter, `models/transfer_room_detector.py` | room survey; robot-only counts as no human | last 4 s: level and shape statistics over 1 s, 2 s and 4 s plus Butterworth band-pass energies | P(human) |
| Room localizer, `models/transfer_room_localizer.py` | room survey with positions | last 2 s as eight 52-subcarrier spectra | probability map over 0.5 m floor cells |

A two-state filter joins the two presence scores. Each score counts relative to its own
threshold and the weaker evidence wins, so a human is declared only when both networks
agree. A grid tracker carries the floor map from frame to frame with a walking-speed
motion model and drops its track after two seconds without a person. All inputs are
relative to an empty-room reference taken from the first eight seconds of the recording.

Both room models are ensembles of MLPs written in NumPy (`models/numpy_mlp.py`:
backpropagation and AdamW, the Linear–SiLU–Linear–SiLU–Linear layout of
`models/csi_mlp.py`). The detector has 15 networks of 63–64–32–2 (93,630 weights), the
localizer 15 networks of 416–128–64–315 (1,231,605 weights). Every training window is
also used played backwards, because a reversed walk is a valid walk in the opposite
direction; without it both networks leaned on the direction the survey was walked in
(localization of a reversed walk fell to 2.1 m).

~~~powershell
# Train the two room models (seconds; repeat when the survey recordings change)
python -m models.transfer_room_detector
python -m models.transfer_room_localizer

# Watch: Empty -> Human -> Robot -> Human -> Empty
python .\simulation\robot_testing\evaluate_3do_transfer.py --gui --speed 4
python .\simulation\robot_testing\evaluate_3do_transfer.py --gui --speed 4 --data datasets/robot_test/sionna_binary_room_holdout.npz

# Metrics for every pipeline, with per-window predictions
python .\simulation\robot_testing\evaluate_3do_transfer.py
python .\simulation\robot_testing\evaluate_3do_transfer.py --data datasets/robot_test/sionna_binary_room_holdout.npz --out slam_out/3do_sionna_room_holdout

# Same walks in the opposite direction
python .\simulation\robot_testing\evaluate_3do_transfer.py --reverse-walks
~~~

The graph shows the 3DO presence network, the room robot filter and the joint decision.
During the robot period the 3DO trace stays near 1 while the robot filter stays near 0.
`--only room_adapted` benchmarks one pipeline, `--no-3do-gate` runs the room models
without the 3DO network, and `--model combined` brings back the earlier replay.

Training holds one survey recording out at a time, so each is scored only by networks
that never saw it (1,065 windows in total):

| Leave-one-recording-out | Recall | Robot false alarms | Empty false alarms | Median XY | p90 XY |
| --- | ---: | ---: | ---: | ---: | ---: |
| Detector, as recorded | 98.2% | 1.6% | 0.0% | | |
| Detector, played backwards | 96.9% | 3.3% | 0.0% | | |
| Localizer with tracker, as recorded | | | | 0.57 m | 3.32 m |
| Localizer with tracker, played backwards | | | | 0.59 m | 2.38 m |
| Always the survey's mean position | | | | 1.75 m | 2.19 m |

Four of the five recordings localize at 0.40–0.59 m median when held out. Seed 103
reaches 2.47 m as recorded and 0.96 m played backwards: its fingerprints differ from the
other four at the same positions. Pooled over the five, 77 of 490 held-out frames are off
by more than 2 m, and 56 of those are in seed 103.

Full pipeline on the two recordings kept out of all fitting (213 scored windows each:
98 human, 49 robot-only, 66 empty):

| Recording | Pipeline | Accuracy | Recall | Robot false alarms | Empty false alarms | Median XY | p90 XY |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| seed 41 | 3DO presence only (before) | 79.8% | 100% | 87.8% | 0.0% | 1.80 m | 2.97 m |
| seed 41 | room_adapted | 100% | 100% | 0.0% | 0.0% | 0.41 m | 0.98 m |
| seed 41, walks reversed | room_adapted | 100% | 100% | 0.0% | 0.0% | 0.31 m | 0.66 m |
| seed 401 | 3DO presence only (before) | 80.8% | 100% | 83.7% | 0.0% | 1.71 m | 2.83 m |
| seed 401 | room_adapted | 98.1% | 98.0% | 4.1% | 0.0% | 0.42 m | 1.01 m |
| seed 401, walks reversed | room_adapted | 97.2% | 95.9% | 4.1% | 0.0% | 0.45 m | 2.56 m |

XY errors cover every human window, detected or missed. These room_adapted rows were
produced in a workspace without PyTorch, with the 3DO presence network evaluated by a
NumPy port of the same checkpoint that reproduces its saved metrics exactly; rerun the
benchmark commands above to regenerate them with the PyTorch model.

What these numbers do and do not show:

* All recordings come from one simulated room, and every walk is a loop around the same
  area. A survey for real use should cover the floor with varied paths and speeds.
* The simulated person and robot are rigid boxes re-traced every 0.5 s, so their motion
  spectra are alike. Retraining without the Butterworth bank changes little here (recall
  96.1%, robot false alarms 0.8%), and the bank alone reaches 71.4% recall at 12.2% robot
  false alarms. The separation comes mostly from how strongly and how frequency-selectively
  each mover disturbs the channel. Real gait and motor vibration should give the bank more
  to work with.
* Decisions lag state changes by up to about four seconds, the length of the CSI history.
* A new room, a moved link or a changed layout needs its own empty capture, robot-only
  capture and position survey. The geometry stored in each checkpoint is checked against
  the recording.
* Nothing here has been measured on real hardware.

| File | Purpose |
| --- | --- |
| models/numpy_mlp.py | NumPy MLP, backpropagation, AdamW and the training loop. |
| models/transfer_room_detector.py | Robot-aware detector: features, training, held-out report, presence filter. |
| models/transfer_room_localizer.py | Heatmap localizer: features, training, held-out report, grid tracker. |
| slam_out/transfer_room_detector.npz, transfer_room_localizer.npz | Trained ensembles. |
| slam_out/transfer_room_detector_dev.json, transfer_room_localizer_dev.json | Held-out development metrics per recording. |

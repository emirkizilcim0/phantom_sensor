# Robot-carried receiver: LiDAR SLAM + CSI, robot→person distance, LoS / NLoS

This is the companion to `slam/lidar_slam.py`. Here a single ESP32 **transmitter (Tx) is fixed** on a
wall, and the **robot carries the LiDAR and an ESP32 receiver (Rx)**. While it moves through a
building, the robot:

* maps the building;
* finds the person;
* reports the robot→person distance;
* says whether the person is in line of sight (**LoS**) or behind a wall or obstacle (**NLoS**);
* shows everything on a SLAM map centred on the robot, with the robot at (0, 0).

**Presence and localization are decided by neural networks.** Two networks decide:

* the **human presence network**: nobody / person in LoS / person in NLoS;
* the **human localization network**: where the person is, also behind walls.

Their evidence comes from other trained models:

* a **DR-SPAAM-style LiDAR detector**, after
  [RWTHVision/2D_lidar_person_detection](https://github.com/RWTHVision/2D_lidar_person_detection);
* the **CSI models** on the Tx → robot link.

Arithmetic is used only to turn the networks' outputs into a distance and a "±". SLAM, which builds
the robot's map and pose, is a classical algorithm.

The mission replay (`slam/robot_rx_slam.py`) and the drivable simulator (`slam/robot_rx_pygame.py`)
run the same code, `slam/person_fusion.py`. The building comes from the S3DIS scans already used by
`lidar_slam.py`, and the radio from Sionna ray tracing. All numbers below come from the JSON files
named next to them.

---

## 1. The models

Hardware: **one fixed ESP32 Tx** and **one ESP32 Rx on the robot**, nothing else.

| Role | Model | File / checkpoint | When it runs | Output |
|---|---|---|---|---|
| Evidence | **LiDAR person detector** (DR-SPAAM style) | `models/lidar_person_detector.py` → `slam_out/lidar_person.pt` | every scan | person candidates: position and score |
| Evidence | **3DO network** + **multi-room detector** | `3do_presence.pt`, `domain_presence_erm.pt` (unseen-room work) | robot still | two presence scores per 4 s of CSI |
| Evidence | **Robot-link CSI head** | `models/robot_link_presence.py` → `slam_out/robot_link_presence.npz` | robot still, every 0.25 s | a score and 8 features: is a moving person disturbing the Tx → robot link? |
| **Decision** | **Human presence network** | `models/human_presence_net.py` → `slam_out/human_presence_net.pt` | every scan (5.5 Hz) | P(nobody), P(person, LoS), P(person, NLoS) |
| **Decision** | **Human localization network** | `models/human_localization_net.py` → `slam_out/human_localization_net.pt` | every scan | heatmap over 0.25 m cells + sub-cell offset → position |

Each stop or sensing pause has its own empty-building CSI reference. In the missions it is recorded
during the mapping run; in the drivable simulator it is rendered at the spot where the robot stops.

**Why the robot's Rx cannot sense while driving (measured).** Every CSI model compares the signal
with an empty-building reference for the same link. I recorded an empty pass along a 12 s corridor
stretch, then repeated it with a 2 cm path deviation, and compared the two after compensating with
the empty pass:

| | Log-amplitude variation |
|---|---:|
| Receiver moving, no compensation | 0.709 |
| Compensated by the empty pass, 2 cm off path | 0.372 |
| Same, with a person 1.8 m away | 0.360 |
| Noise floor, stationary | 0.028 |

At 2.4 GHz the signal fades over a few centimetres. The robot's own motion therefore leaves 13× the
noise floor even after compensation, and the person's effect is invisible underneath. Doppler
separation also failed. So CSI is an input to the networks only while the robot stands still. While
the robot drives, the networks work from LiDAR and their own memory.

---

## 2. A person between the Tx and the Rx was sometimes missed: why, and the fix

The old CSI decision fused the 3DO network and the multi-room detector, then required a motion
test. Both networks were trained on fixed room links and look mostly at how the *pattern* across
subcarriers changes. A person crossing the direct Tx → Rx path mostly changes the *whole* link at
once (all subcarriers dim together while the body blocks the direct path). Each network's own
normalisation partly removes that kind of change.

`models/robot_link_presence.py` is a small learned head on top of the two networks. It adds
features that keep that signal, all measured relative to the packet noise of that stop's empty
reference:

* the common (all-subcarrier) change;
* the subcarrier-selective change;
* the strongest coherent mode across subcarriers (first singular value);

each over the whole 4 s and over the last second. It is a logistic model with non-negative weights.
Its score and features are inputs of the two decision networks.

| Person detected while the robot is still (`slam_out/robot_link_presence.json`, test mission) | Old fusion | CSI head |
|---|---:|---:|
| Person within 1 m of the Tx–Rx segment ("between the anchors") | 27% | **83%** |
| Person near the link (detour ≤ 1.5 m) | 15% | **57%** |
| Person anywhere | 5% | **33%** |
| Empty windows called "person" | 0% | **0%** |

Unseen building (Area_5, `datasets/robot_rx/area5_link_crossing.npz`), a person walking between
the radios on two different links: 48% and 97% with the old fusion, **100% and 100%** with the
head, 0% on empty links.

---

## 3. The missions: what is simulated (`simulation/s3dis_robot_mission.py`)

| Item | Simulation |
|---|---|
| Buildings | 13.6 × 14 m windows of S3DIS **Area_1** and **Area_5** (offices, corridors, open rooms) |
| Radio scene | Wall raster → 2.8 m plasterboard boxes; furniture → 0.8 m wooden boxes; concrete floor |
| Tx | One ESP32, 1.3 m high, near the middle of the window |
| Robot | 0.2 m radius, 0.4 m/s; metal body box; **Rx on a 0.8 m mast** |
| Route | 8 patrol stops plus short sensing pauses every 2.5 m, joined by A* paths through the doors |
| Person | Random walk at 0.6–0.9 m/s with short pauses; absent at about a quarter of the stops |
| LiDAR | RPLIDAR-style: 360 beams at 5.5 Hz, 12 m range, 1 cm noise; clockwise angles in mm, like the real sensor. Missions are recorded with the person as a 0.2 m circle; for training, every mission is also raycast again with two walking legs (as in the drivable simulator) |
| Odometry | Distance and yaw per scan, with 2% / 0.3° noise |
| CSI | Tx → robot-Rx, 52 subcarriers at 100 Hz; Sionna with depth 5 and 200k rays; 2% receiver noise |

Each mission has a mapping run (building empty: map + one empty CSI reference per stop) and a patrol
(person present; stop poses repeat with 3 cm error).

Twelve missions, rendered by `scripts/run_robot_rx_pipeline.ps1`:

| Use | Missions |
|---|---|
| Training | `area1_mission`, `area1_mideast_s11`, `area1_midwest_s12`, `area1_south_s13` (Area_1), `area5_a_s21` … `area5_e_s25` (Area_5) |
| Validation (checkpoint and threshold choice) | `area1_mission_s2` |
| Test | `area1_north_s3` (Area_1 north offices, never trained on), `area5_test_s31` (an Area_5 window never trained on) |

---

## 4. LiDAR SLAM (`slam/scan_matching_slam.py`)

* BreezySLAM lost track in this corridor-and-office window (0.7–1.7 m mean pose error), so the
  pipeline uses a small, transparent SLAM: wheel-odometry prediction, correlative scan-to-map
  matching (±0.2 m / ±4° against a likelihood field, then sub-cell refinement) and a 5 cm log-odds
  occupancy grid. A `hits` map keeps thin furniture that rays graze past.
* **Input** is exactly what an RPLIDAR plus wheel encoders give: clockwise angles in mm, forward mm and
  counter-clockwise yaw.
* **Accuracy** over the mapping runs: 1.2–3.3 cm mean pose error.

---

## 5. The LiDAR person detector (`models/lidar_person_detector.py`)

The same method as DROW3 / DR-SPAAM (Jia, Hermans, Leibe, IROS 2020). It is re-implemented and
trained here on scans of this simulated RPLIDAR; no code or weights are copied.

1. **Cutouts.** For every beam: the scan points inside a 1.0 m wide window around that beam's return,
   resampled to 48 points, depth-clipped to ±0.5 m and normalised. A second channel carries the range.
2. **1D CNN** (three conv blocks, 32/64/96 channels) → one feature per beam.
3. **Spatial-attention memory (DR-SPAAM).** Each beam's feature is fused with the memory of earlier
   scans in a ±7-beam neighbourhood, with learned attention weights. The memory is rotated by the
   robot's heading change from SLAM and updated auto-regressively (α = 0.5).
4. **Heads:** P(this point belongs to a person) and the offset to the person's centre. Every beam
   votes, and votes within 0.5 m are merged into candidates.

In the pipeline its candidates (up to 8 per scan, with their scores, *no threshold*) go into the
two decision networks. Those networks also see the map, so they learn which candidates are chair
legs.

Training: simulated scan sequences in Area_1 outside the northern test window (0–2 people as two
scissoring legs or a torso) plus the training mission's patrol scans. Its own test, per scan, with a
map check, 0.5 m match (`slam_out/lidar_person.evaluation.json`):

| Test set | DR-SPAAM model | Previous geometric rule |
|---|---|---|
| North mission (person = 0.2 m circle), 1730 scans | F1 **0.95** (precision 1.00, recall 0.91), centre error **1.3 cm** | F1 0.97 (1.00 / 0.93), 7.7 cm |
| **Area_5, never used in training** (two legs or a torso, 0–2 people), 3000 scans | F1 **0.92** (precision 0.93, recall 0.90), 3.3 cm | F1 0.85 (0.93 / 0.77), 7.0 cm |

---

## 6. The two decision networks

### 6.1 Input: one frame per LiDAR scan (`models/tracking_common.py`)

The input only draws what the sensors and upstream models report. It contains no decision.

A **map grid of 0.25 m cells** over the area, with 10 channels:

| Channel | Content |
|---|---|
| 0, 1 | the robot's map: occupied / known free (SLAM mapping run on the robot, or the floor plan in the drivable simulator) |
| 2, 3 | the current scan: cells its beams crossed (free) and the cells they ended in (hit) |
| 4, 5, 6 | the DR-SPAAM candidates: score in their cell, and their position inside the cell |
| 7, 8 | the robot's cell and the Tx's cell |
| 9 | the Tx → robot line, while CSI streams |

A **vector of 11 values**:

* CSI streaming (yes/no);
* the CSI head's score and its 8 standardised features;
* robot moving (yes/no, from wheel odometry).

The vector is broadcast over the grid.

### 6.2 Architecture (both networks)

Both networks use the same backbone:
* Three convolutions (32 channels, dilations 1, 2 and 4: each cell sees about 4 m around it).
* A **ConvGRU**: a recurrent memory with one state per cell.

The ConvGRU is the Deep Tracking idea (Ondruska & Posner, AAAI 2016): the memory carries where
people were and how they move, so a person who walks behind a wall stays in the memory. Nothing
tells the networks how fast people walk or that walls stop them; they learn it from the missions.

* **Presence network:** global average- and max-pooling of the memory, plus the vector → a small
  classifier with three outputs: P(nobody), P(person, LoS), P(person, NLoS).
* **Localization network:** two more convolutions on the memory → per cell, a score (softmax over
  all cells = the heatmap) and a sub-cell offset (dx, dy).

### 6.3 Training

* **Two versions of every mission** (`build_variant` in `models/tracking_common.py`):
  * *circle*: the recorded scans, with the person as a 0.2 m circle;
  * *legs*: the patrol scans raycast again with two walking legs, which is what a LiDAR at robot
    height sees and what the drivable simulator shows. The DR-SPAAM detector runs on these new scans.

  The CSI inputs are the recorded ones in both, because the radio does not depend on the LiDAR body.
* **LoS label = the LiDAR beams actually hit the person** (within 10 m), taken from the raycast. A
  person half-visible at a door edge is LoS; one fully hidden is NLoS. (The first version used a line
  to the body centre on the floor plan, which disagreed with what the LiDAR saw at door edges.)
* **More "nobody" time.** In the legs version, the person leaves for 10–30 s stretches while the
  robot drives (no CSI then, so the recorded CSI stays valid). Nobody is there 17–28% of the time
  instead of 5–10%.
* Spans of 96 scans (17 s) from the 18 training versions. The first 16 steps of each span have no
  loss, because the memory starts empty.
* The area is placed at a random position in a 64 × 64 canvas, with random mirroring and
  transposing. Half the time the map channels come from the SLAM mapping run and half from the
  floor plan.
* **Presence:** cross-entropy with softened class weights (square root of inverse frequency), so
  "always a person" does not look good.
* **Localization:** cross-entropy against a soft target (the true cell and its neighbours) plus an
  offset loss at the true cell, on steps where a person is present.
* AdamW, 3000 steps, on the GPU. The checkpoint with the best validation score is kept.
* The presence threshold is chosen on the validation mission to balance missed people against false
  reports.

### 6.4 What is reported

| Output | Decided by | Arithmetic on top |
|---|---|---|
| Person or not | presence network: 1 − P(nobody) ≥ its threshold | – |
| LoS or NLoS | presence network: the larger of P(LoS) and P(NLoS) | – |
| Position | localization network: most likely cell + its offset | cell centre + offset × 0.25 m |
| Distance | – | from the position to the robot |
| ± | – | spread of the heatmap around the position |

There is no hold time, no walking-speed constant and no "2 of 3 scans" rule any more. The old
Bayes tracker and the link-zone ellipses are removed.

---

## 7. Results

### 7.1 The two networks on their own (true robot poses, SLAM map)

`slam_out/human_presence_net.evaluation.json`, `slam_out/human_localization_net.evaluation.json`.
Every mission is scored twice: with the person as a circle, and with walking legs (the leg version
also has the extra "nobody" stretches and empty stops).

| Presence network (threshold 0.785) | Validation circle / legs | Test north circle / legs | Test unseen Area_5 circle / legs |
|---|---:|---:|---:|
| Visible person reported as LoS | 86% / 86% | 90% / 93% | 94% / 92% |
| Hidden person reported as NLoS | 42% / 45% | 45% / 34% | 49% / 55% |
| A reported hidden person labelled NLoS (not LoS) | 100% / 100% | 100% / 100% | 89% / 92% |
| A reported visible person labelled LoS | 90% / 92% | 94% / 96% | 96% / 96% |
| Person reported while nobody is there | 11% / 7% | 28% / 38% | 44% / 18% |

| Localization network (median error) | Validation circle / legs | Test north circle / legs | Test Area_5 circle / legs |
|---|---:|---:|---:|
| Person visible (LoS) | 3 cm / 5 cm | 3 cm / 6 cm | 2 cm / 5 cm |
| Person hidden (NLoS), all hidden time | 1.79 m / 3.11 m | 1.45 m / 1.22 m | 2.57 m / 2.10 m |

**How the "says LoS but it isn't" problem was fixed.** It came from three things:
* the networks had never seen people as legs, which is what the drivable simulator shows;
* the LoS label was a line to the body centre, which disagreed with the LiDAR at door edges;
* there was little "nobody" data.

After training on circle and leg versions with the LiDAR-hit LoS label, a reported hidden person is
labelled LoS by mistake 0% of the time in Area_1. In the unseen Area_5 window it happens 8–11% of
the time (before: 10% and 20%).

### 7.2 The whole system (mission replay with SLAM poses), Area_1 north test mission

All three pipelines are scored by the same code (`slam_out/robot_rx_nets/comparison.json`):
* **rules:** the committed pipeline (geometric LiDAR rule, CSI fusion + motion gate, occlusion tracker);
* **Bayes tracker:** the previous upgrade;
* **networks:** now.

| Measure | rules | Bayes tracker | **networks** |
|---|---:|---:|---:|
| Visible person reported as LoS | 90% | 92% | **93%** |
| LoS distance error (median) | 6.8 cm | 0.8 cm | **1.7 cm** |
| Hidden person reported as NLoS | 22% | 31% | **49%** |
| &nbsp;&nbsp;while the robot is still | 17% | 32% | **38%** |
| &nbsp;&nbsp;while the robot drives | 23% | 31% | **51%** |
| NLoS position error (median, when reported) | 1.00 m | 1.00 m | **1.29 m** |
| NLoS distance error (median) | 0.50 m | 0.52 m | **0.57 m** |
| LoS/NLoS label correct when reported | 97% | 97% | **97%** |
| Person reported while nobody is there | 8% | 10% | **30%** |
| &nbsp;&nbsp;while the robot is still | 0% | 0% | **50%** |

* **Better:** the networks find hidden people far more often than the hand-made pipelines (49%
  against 22–31%). They keep the same LoS/NLoS accuracy, and LoS distance stays at about 2 cm.
* **Worse: false "person" reports.** When nobody is in the area the networks still report someone 30%
  of the time; the hand-made pipelines did 8–10%. Each mission has only a few real "nobody"
  episodes (2 absent stops, plus the empty stops added in the leg version). The threshold chosen on
  the validation mission (8% false reports there) therefore does not carry over to the test missions
  (18–44%).
* NLoS position is a little less precise than the Bayes tracker's when reported (1.29 m against
  1.00 m), because the networks also report harder, longer-hidden cases.
* Not re-run in this round: full replays of the validation and Area_5 missions (their network-only
  results are in 7.1).

## 8. Limitations

* **Simulated physics.** The "human" is a rigid wooden box for the radio and circles or legs for
  the LiDAR. Through-wall CSI sensing is weak in this simulation and must be measured on hardware.
* **CSI is an input only while the robot is still, and it senses only motion.** A person standing
  still behind a wall is invisible to CSI; the networks then rely on their memory.
* **"Nobody" is the weakest decision.** It needs many empty episodes, and the missions have few. More
  missions with the person absent at more stops (`--absent 0.5`) are the next step.
* **Data.** Twelve missions, about 30 000 scans. The networks learned what these buildings and this
  walker allow; other buildings, several people or a different gait need more missions.
* **Sim-to-real.** On the real robot:
  * fine-tune the LiDAR detector on recorded scans;
  * record missions (LiDAR labels the person whenever visible) and fine-tune both decision networks.

  `ScanMatchingSlam.update()`, `LidarPersonDetector` and `PersonFusion` already take real RPLIDAR
  scans and CSI windows.

---

## 9. Commands (PowerShell, project root)

```powershell
# Everything: render missing missions, train all models, run the replays, open the viewer
powershell -ExecutionPolicy Bypass -File .\scripts\run_robot_rx_pipeline.ps1 -Gui

# The two decision networks only (missions and upstream models already there)
python -m models.human_presence_net train
python -m models.human_localization_net train
python -m models.human_presence_net evaluate
python -m models.human_localization_net evaluate

# Mission replay: live robot-centred viewer, or metrics only
python slam/robot_rx_slam.py --mission datasets/robot_rx/area1_north_s3.npz
python slam/robot_rx_slam.py --no-gui --mission datasets/robot_rx/area5_test_s31.npz --out slam_out/robot_rx/area5_test_s31

# Drive it yourself
python slam/robot_rx_pygame.py
```

Each replay writes `metrics.json` and `timeline.csv`. The CSV has one row per scan: time, stop, robot
pose, status, estimated position, distance and ±, the three presence probabilities, the LiDAR and CSI
scores, and the ground truth.

---

## 10. Drive it yourself (`slam/robot_rx_pygame.py`)

```powershell
python slam/robot_rx_pygame.py
```

A pygame game loop. Sionna runs in a separate worker process, so ray tracing never blocks the window.

| Key | Action |
|---|---|
| W/S or ↑/↓ | drive forward / back |
| A/D or ←/→ | turn |
| (release the keys) | 0.4 s later CSI starts streaming into the networks, every 0.25 s, for as long as you stay still |
| P | person leaves / returns |
| T | show / hide the true person |
| H | heading-up view |
| +/- | zoom |
| Esc | quit |

On the map:

* blue dots: the LiDAR scan;
* purple: the Tx, the link, and while sensing three soft rings (0.5 / 3 / 5 m detour) labelled with the measured
  Wi-Fi catch rate inside each (from `slam_out/active_sensing_study.json`; drawn for orientation only, no model uses them);
* green circle: LoS;
* red circle + orange: NLoS and the localization network's heatmap;
* light green dot: the true person (T).

The panel shows the presence network's three probabilities, the result with distance and ±, the CSI
head's score, and a 30 s plot of P(person) (green) and the CSI head (purple).

# Robot-carried receiver: LiDAR SLAM + CSI, robot→person distance, LoS / NLoS

This is the companion to `slam/lidar_slam.py`. Here a single ESP32 **transmitter (Tx) is fixed** on a
wall, and the **robot carries the LiDAR and an ESP32 receiver (Rx)**. While it moves through a
building, the robot:

* maps the building;
* finds the person;
* reports the robot→person distance;
* says whether the person is in line of sight (**LoS**) or behind a wall or obstacle (**NLoS**);
* shows everything on a SLAM map centred on the robot, with the robot at (0, 0).

Every decision comes from a **trained model**. LiDAR helps only by seeing the person directly, and
that detector is itself a network, re-implemented after
[RWTHVision/2D_lidar_person_detection](https://github.com/RWTHVision/2D_lidar_person_detection)
(DR-SPAAM). The mission replay (`slam/robot_rx_slam.py`) and the drivable simulator
(`slam/robot_rx_pygame.py`) run the same code, `slam/person_fusion.py`.

The building comes from the S3DIS scans already used by `lidar_slam.py`, and the radio from Sionna
ray tracing. All numbers below come from the JSON files named next to them.

---

## 1. The models, and when each one works

Hardware: **one fixed ESP32 Tx** and **one ESP32 Rx on the robot**, nothing else.

| Model | File / checkpoint | Works | Tells you |
|---|---|---|---|
| **LiDAR person detector** (DR-SPAAM style) | `models/lidar_person_detector.py` → `slam_out/lidar_person.pt` | every scan, driving or stopped | people LiDAR sees directly, with a cm-level distance → **LoS** |
| **3DO network** + **multi-room detector** | `3do_presence.pt`, `domain_presence_erm.pt` (unseen-room work) | robot still | inputs to the CSI head |
| **Robot-link CSI head** | `models/robot_link_presence.py` → `slam_out/robot_link_presence.npz` | robot still: every 0.25 s on the last 4 s | P(a moving person disturbs the Tx → robot link) → **NLoS (CSI)** when LiDAR does not see them |
| **CSI link-zone likelihood** | `models/link_zone_localizer.py` → `slam_out/link_zone.npz` | robot still | how close to the Tx → Rx line the person probably is |
| **Person tracker** (Bayes filter) | `slam/person_fusion.py` | always | where the person can be: walking model + LiDAR detections + LiDAR's negative information + CSI link zones → position for **NLoS** |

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
separation was also tried and failed: deep fades the receiver drives through produce bursts up to
6×10⁻² in the 7–15 Hz band, against 2.7×10⁻³ for a walking person nearby. A single amplitude-only
receiver on a moving robot cannot sense a person; that would need CSI phase or an antenna array. So
CSI senses whenever the robot is still, and continuously for as long as it stays still.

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

each over the whole 4 s and over the last second. It is a logistic model with non-negative weights,
so more motion can never mean "nobody". It is trained on the first mission, its threshold is chosen
so that no empty window of the second mission fires, and it is tested on the third.

| Person detected while the robot is still (`slam_out/robot_link_presence.json`, test mission) | Old fusion | CSI head |
|---|---:|---:|
| Person within 1 m of the Tx–Rx segment ("between the anchors") | 27% | **83%** |
| Person near the link (detour ≤ 1.5 m) | 15% | **57%** |
| Person anywhere | 5% | **33%** |
| Empty windows called "person" | 0% | **0%** |

Unseen building (Area_5, `datasets/robot_rx/area5_link_crossing.npz`), a person walking between
the radios on two different links:

| | Old fusion | CSI head |
|---|---:|---:|
| Link 1, walking between | 48% | **100%** |
| Link 2, walking between | 97% | **100%** |
| Both links, empty | 0% | **0%** |

Far from the link, a single receiver still rarely notices a person through walls. This is the
simulated physics: a wooden-box "person" and ray-traced walls that cost two interactions each.

---

## 3. The mission: what is simulated (`simulation/s3dis_robot_mission.py`)

| Item | Simulation |
|---|---|
| Building | A 13.6 × 14 m window of S3DIS **Area_1** (offices, corridor, open room). Default x ∈ [−21.6, −8], y ∈ [3, 17]. The test mission uses the northern offices, y ∈ [27, 41] |
| Radio scene | Wall raster → 2.8 m plasterboard boxes; furniture → 0.8 m wooden boxes; concrete floor |
| Tx | One ESP32 on a corridor wall, 1.3 m high (`--tx`) |
| Robot | 0.2 m radius, 0.4 m/s; metal body box; **Rx on a 0.8 m mast** |
| Route | Patrol stops spread over the rooms plus short sensing pauses, joined by A* paths through the doors |
| Person | Random walk at 0.6–0.9 m/s through rooms and corridor, with short pauses; sometimes absent, to measure false alarms |
| LiDAR | RPLIDAR-style: 360 beams at 5.5 Hz, 12 m range, 1 cm noise; **clockwise angles in mm**, like the real sensor. In the recorded missions the person is a 0.2 m circle; in the drivable simulator, two walking legs (`leg_circles`), which is what a LiDAR at robot height sees |
| Odometry | Distance and yaw per scan, with 2% / 0.3° noise |
| CSI | Tx → robot-Rx, 52 subcarriers at 100 Hz; Sionna with depth 5 and 200k rays; 2% receiver noise |

Each mission has two runs:

1. **Mapping run (calibration).** The building is empty. The robot drives the route and records each
   stop's empty CSI.
2. **Patrol.** The person is present. The robot repeats the route; stop poses repeat with **3 cm** error,
   as a real robot's would.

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

The same method as DROW3 / DR-SPAAM (Jia, Hermans, Leibe, IROS 2020). The code and weights are not
copied from the repository: the method is re-implemented and trained here on scans of this
simulated RPLIDAR.

1. **Cutouts.** For every beam: the scan points inside a 1.0 m wide window around that beam's return,
   resampled to 48 points, depth-clipped to ±0.5 m and normalised. A person looks the same at 1 m
   and at 8 m. A second channel carries the range, because point density depends on it.
2. **1D CNN** (three conv blocks, 32/64/96 channels) → one feature per beam.
3. **Spatial-attention memory (DR-SPAAM).** Each beam's feature is fused with the memory of earlier
   scans in a ±7-beam neighbourhood, with learned attention weights. The memory is first rotated by the
   robot's heading change from SLAM, then updated auto-regressively (α = 0.5). A leg hidden behind
   the other leg in one scan stays supported by the previous scans.
4. **Heads:** P(this point belongs to a person) and the offset from the point to the person's
   centre. Each beam votes for a centre, and votes within 0.5 m are merged.
5. **Map check:** a detection must lie in known free space, ≥ 0.15 m from obstacles, which rejects
   chair legs and wall corners. **Confirmation:** a detection scoring ≥ 0.5 is reported at once; a
   weaker one must recur within 1 m in 2 of the last 3 scans.

Training data: simulated sequences in Area_1 *outside* the northern test window (random robot motion;
0–2 people as two scissoring legs or as a torso), plus the training mission's patrol scans. The
thresholds are chosen on the second mission and fresh simulated sequences. It is tested on the north
mission and on **Area_5**, a building never used in training.

Per-scan test results (`slam_out/lidar_person.evaluation.json`; a detection within 0.5 m of a person
counts; before the 2-of-3 confirmation):

| Test set | DR-SPAAM model + map check | Previous geometric rule |
|---|---|---|
| North mission (recorded patrol, person = 0.2 m circle), 1730 scans | F1 **0.95** (precision 1.00, recall 0.91), AP 0.94, centre error **1.3 cm** | F1 0.97 (1.00 / 0.93), centre error 7.7 cm |
| **Area_5, a building never used in training** (two legs or a torso, 0–2 people), 3000 scans | F1 **0.92** (precision 0.93, recall 0.90), AP 0.90, centre error 3.3 cm | F1 0.85 (0.93 / 0.77), centre error 7.0 cm |

* On the recorded missions, the geometric rule is about as good: their person is a simple circle in
  open floor. Where people look like people at LiDAR height (two legs) and the building is new, the
  model finds 90% against 77%. It also puts the centre 5× more precisely.
* Without the map check, the network alone makes many false detections on furniture in an unseen
  building (precision 0.18), so the map check is part of the detector.
* The 0.15 m clearance and the confidence-0.5 confirmation rule were set after the first full
  replays. Recall on the SLAM-built map was lower (84% on the north mission) than on the floor plan
  (91%): SLAM walls are a little thicker, and the 2-of-3 rule dropped first sightings. Both values
  were chosen on the validation mission and on simulated validation scans: recall 80% → 87% there,
  no false detections.

---

## 6. Where the NLoS person is: the person tracker (`slam/person_fusion.py`)

A Bayes filter over 0.25 m walkable cells. Cells are small enough that 0.1–0.2 m walls separate the
rooms, so belief cannot leak through a wall.

* **Walking model.** The person walks at about 1 m/s and turns now and then. After *t* seconds
  unseen they can be about √t m away, through doors only (mass reflects off walls).
* **LiDAR detection.** The belief collapses on it (σ 0.3 m).
* **LiDAR sees nobody.** Every cell LiDAR can see within 10 m is multiplied by 0.15, because the
  detector would have reported a person there with about 85% probability. This is negative
  information: they are probably not where LiDAR can see.
* **CSI link zones** (`models/link_zone_localizer.py`). The CSI head's score predicts which
  excess-path zone the person is in. The excess path is |P−Tx| + |P−Rx| − |Tx−Rx|, and the zones are
  0–0.5, 0.5–1.5, 1.5–3, 3–6 and over 6 m: ellipses around the link, like Fresnel zones. A high score
  favours the thin ellipse around the Tx → robot line, and a low score favours the far zones. Sixteen
  overlapping decisions share one 4 s window, so each counts 1/16. Every stop is a different link, so
  stops intersect.

  The information is real but weak. On missions not used for fitting it is +0.18 and +0.14 nats per
  decision over the zone prior (`slam_out/link_zone.json`). One amplitude-only link cannot give a
  2-D position; this is all it can contribute.

The estimate is the peak of the belief smoothed over about 1 m, refined to the belief-weighted centre
within 1 m. The **±** is the overall spread of the belief.

| Status | When | Position / distance |
|---|---|---|
| **LoS (LiDAR model)** | the detector sees the person (confirmed) | the detection; distance robot → body centre |
| **NLoS (CSI)** | robot still; CSI head ≥ its threshold; LiDAR sees nobody | the tracker's estimate ± spread |
| **NLoS (tracked)** | no sensor sees them now, the last evidence is < 8 s old, and the spread is < 2.5 m | the tracker's estimate ± spread |
| none | otherwise | – |

**Calibration** is part of the pipeline. Every stop's empty reference is motion-checked
(`MOTION_LIMIT` 2.0), and a stop that fails is excluded from CSI decisions.

---

## 7. Results (mission replay, `slam/robot_rx_slam.py`)

"Old" is the committed pipeline before this upgrade: geometric LiDAR rule, 3DO + multi-room fusion with
a motion gate, and the occlusion tracker. It is re-run on the same missions, and both pipelines are
scored by the same code (`slam_out/robot_rx_baseline`, `slam_out/robot_rx_models`,
`slam_out/robot_rx_models/comparison.json`). The models were fitted on the training mission;
thresholds were chosen on the validation mission; the north mission is the test.

| Measure | training mission: old → new | validation mission: old → new | test mission (north): old → new |
|---|---:|---:|---:|
| LiDAR finds a visible person (LoS, <= 10 m) | 84% → **94%** | 89% → **87%** | 90% → **92%** |
| LoS distance error (median) | 6.7 cm → **0.6 cm** | 6.7 cm → **0.7 cm** | 6.8 cm → **0.8 cm** |
| CSI calls a present person, robot still | 28% → **54%** | 6% → **32%** | 5% → **32%** |
|   same, person near the Tx-Rx link | 34% → **67%** | 0% → **84%** | 12% → **53%** |
| CSI calls a person when nobody is there | 0% → **0%** | 0% → **0%** | 0% → **0%** |
| Hidden (NLoS) person reported as NLoS | 25% → **29%** | 22% → **30%** | 22% → **31%** |
|   same, while the robot is still | 14% → **37%** | 1% → **29%** | 0% → **24%** |
| NLoS distance error (median) | 0.65 m → **0.60 m** | 0.45 m → **0.57 m** | 0.50 m → **0.52 m** |
| NLoS position error (median) | 1.21 m → **0.87 m** | 1.12 m → **1.08 m** | 1.00 m → **1.00 m** |
| LoS/NLoS label correct when reported | 92% → **94%** | 96% → **95%** | 97% → **97%** |
| Any report while nobody is there | 0% → **0%** | 0% → **10%** | 8% → **10%** |
|   same, while the robot is still | 0% → **0%** | 0% → **0%** | 0% → **0%** |

* **CSI finds a person behind a wall far more often.** While the robot is still, the share of
  present-person time called "person" rose from 5–6% to 32% on the held-out missions, and from
  0–12% to 53–84% when the person is near the Tx–Rx link. Empty time is still never called
  "person".
* **LoS distance** is now under 1 cm: the network regresses the body centre.
* **NLoS position.**
  * After a LiDAR sighting (tracked), the median position error is 0.73–0.95 m.
  * From CSI alone, long after any sighting, it is 1.2 m, 2.9 m and 6.0 m on the three missions.
    One amplitude-only link cannot localize; the ± on the screen shows this.
* **"Any report while nobody is there" (10%).** This is the tracked hold during the first 2.5–3 s
  after the simulated person disappears: the simulation removes them instantly instead of letting
  them walk out. None of it comes from the CSI or LiDAR models (0% while the robot is still).

### Tried and rejected

| Idea | Result | Decision |
|---|---|---|
| Room-trained cell scorer (`domain_localizer.pt`) on the building map | 8.8 m position error; worse than uniform | rejected: room-scale features do not transfer to a multi-room building |
| The same scorer fine-tuned on robot stops (`models/train_robot_grid_localizer.py`, `simulation/robot_testing/evaluate_robot_rx_grid.py`) | top-1 1 m cell 0%, top-3 2.7%, median error 3.2 m (north) | rejected: one link has too little information for a cell-by-cell map |
| CSI zones combined over a whole stop without forgetting | −0.49 nats on the test mission (worse than no CSI) | rejected: the person changes zone within seconds; the tracker's walking model forgets instead |
| CSI while driving (empty-pass compensation, Doppler band) | person invisible under the receiver's own fading | rejected (section 1) |

---

## 8. Limitations

* **Simulated physics.** The "human" is a rigid wooden box for the radio and circles for the LiDAR.
  Through-wall CSI sensing is weak in this simulation and must be measured on hardware.
* **CSI senses only while the robot is still, and only motion.** A person standing still behind a
  wall is not sensed by CSI.
* **One link localizes weakly.** Long after the last LiDAR sighting, NLoS position is "somewhere
  LiDAR cannot see, probably near the link if CSI fires": expect metres, which the ± shows.
* **Sim-to-real for the LiDAR network.** It is trained on simulated RPLIDAR scans. On the real robot,
  record a few minutes of scans with people walking, label them (or use the official DR-SPAAM
  weights from the repository for a first pass), and fine-tune.
* **No live ingestion yet.** `ScanMatchingSlam.update()` and `LidarPersonDetector.predict_map()`
  already take real RPLIDAR scans; the ESP32 stream would feed `PersonFusion.csi_window()`.

---

## 9. Commands (PowerShell, project root)

```powershell
# One command: (render the missions,) train the three robot-side models, run the missions, open the viewer
powershell -ExecutionPolicy Bypass -File .\scripts\run_robot_rx_pipeline.ps1 -SkipRender -Gui

# Train / test the models one by one (fit on area1_mission, thresholds on _s2, test on area1_north_s3)
python -m models.robot_link_presence             # CSI head
python -m models.link_zone_localizer             # CSI link zones
python -m models.lidar_person_detector train     # DR-SPAAM-style LiDAR detector (a few minutes on a GPU)
python -m models.lidar_person_detector evaluate  # test: north window + unseen Area_5

# Mission replay: live robot-centred viewer, or metrics only
python slam/robot_rx_slam.py --mission datasets/robot_rx/area1_mission.npz
python slam/robot_rx_slam.py --no-gui --mission datasets/robot_rx/area1_north_s3.npz --out slam_out/robot_rx/area1_north_s3

# Drive it yourself
python slam/robot_rx_pygame.py
```

Each replay writes `metrics.json` and `timeline.csv`. The CSV has one row per scan with: time, stop,
robot pose, status and source, estimated position, distance and spread, the LiDAR and CSI scores,
and the ground truth (position, distance, LoS).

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
| (release the keys) | 0.4 s later CSI starts streaming, and the CSI head decides every 0.25 s for as long as you stay still |
| P | person leaves / returns |
| T | show / hide the true person |
| H | heading-up view |
| +/- | zoom |
| Esc | quit |

On the map:

* blue dots: the LiDAR scan;
* purple: the Tx, the Tx → robot link, and while sensing the 0.5 m link-zone ellipse, where a moving
  person is caught best;
* green circle: LoS detection;
* red circle + orange shading: NLoS estimate and where the person can be;
* light green dot: the true person (T).

The panel shows the fused result, the CSI head's score with the 3DO and detector scores, a 30 s plot
of the CSI head, and the LiDAR detector's score. The floor plan stands in for the map of an earlier
empty mapping run.

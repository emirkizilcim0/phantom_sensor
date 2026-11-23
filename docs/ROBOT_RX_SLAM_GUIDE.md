# Robot-carried receiver: LiDAR SLAM + CSI, robot→person distance, LoS / NLoS

This is the companion to `slam/lidar_slam.py`. Here a single ESP32 **transmitter (Tx) is fixed** on a
wall, and the **robot carries the LiDAR and an ESP32 receiver (Rx)**. While it moves through a
building, the robot:

* maps the building;
* finds the person;
* reports the robot→person distance;
* says whether the person is in line of sight (**LoS**) or behind a wall or obstacle (**NLoS**);
* shows everything on a SLAM map centred on the robot, with the robot at (0, 0).

The building comes from the S3DIS scans already used by `lidar_slam.py`. The radio comes from Sionna
ray tracing, and the models are the ones trained in the unseen-room work. All numbers below come from
`slam_out/robot_rx/*/metrics.json`.

---

## 1. Three sensors, and when each one works

Hardware: **one fixed ESP32 Tx** and **one ESP32 Rx on the robot**, nothing else.

| Sensor | Works | Tells you |
|---|---|---|
| **LiDAR on the robot** | always, driving or stopped | a person in line of sight, with a cm-accurate distance → **LoS** |
| **CSI on the Tx → robot-Rx link** | while the robot is still: at the 8 patrol stops and at **short sensing pauses (5 s every 2.5 m)** | a moving person, also behind walls → **NLoS (csi)** if LiDAR cannot see them |
| **Occlusion tracker** (LiDAR history) | always | where a person who just walked out of view must be → **NLoS (tracked)** for up to 5 s |

Each pause and stop has its own empty-building reference, recorded at the same spot during the
mapping run. A 4 s window is needed, so a 5 s pause gives about 1 s of CSI decisions.

**Also tested and rejected: sensing while driving with Doppler separation.** The static room only
makes the moving receiver's amplitude fluctuate up to 2v/λ (6.4 Hz at 0.4 m/s), so in principle
energy above that would come from a person. In practice, deep fades the receiver drives through
produce bursts up to 6×10⁻² in the 7–15 Hz band, against a median of 2.7×10⁻³ for a walking person
nearby. Not one second stood out. A single amplitude-only receiver on a moving robot cannot sense a
person; that would need CSI phase or an antenna array.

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
noise floor even after compensation, and the person's effect is invisible underneath. So the robot's
Rx senses at stops (one empty reference per stop), and continuous CSI comes from the fixed wall links.

**Reading the graph.**

* Every model curve is scaled so that **0.5 is that model's own threshold**. The raw scores have
  different thresholds (3DO 0.66; multi-room detectors 0.80–0.87), which made "1.0 and 0.85 but final
  0.15" look contradictory.
* "Human (final)" requires **both** models to agree (weakest-evidence fusion).
* The purple line is the fused person evidence from all sensors.
* Grey shading marks driving, when only the robot's Rx is paused.

---

## 2. The mission: what is simulated (`simulation/s3dis_robot_mission.py`)

| Item | Simulation |
|---|---|
| Building | A 13.6 × 14 m window of S3DIS **Area_1** (offices, corridor, open room). Default x ∈ [−21.6, −8], y ∈ [3, 17]. The test mission uses the northern offices, y ∈ [27, 41] |
| Radio scene | Wall raster → 2.8 m plasterboard boxes; furniture → 0.8 m wooden boxes; concrete floor. 128–141 wall boxes and 206–314 furniture boxes |
| Tx | One ESP32 on a corridor wall, 1.3 m high (`--tx`) |
| Robot | 0.2 m radius, 0.4 m/s, turns in place at 25°/s; metal body box; **Rx on a 0.8 m mast** |
| Route | 8 patrol stops spread over the rooms (farthest-point sampling), joined by A* paths through the doors |
| Person | Random walk at 0.6–0.9 m/s through rooms and corridor, with short pauses. Absent at 25% of the stops, to measure false alarms |
| LiDAR | RPLIDAR-style: 360 beams at 5.5 Hz, 12 m range, 1 cm noise; **clockwise angles in mm**, like the real sensor; the person is a 0.2 m circle |
| Odometry | Distance and yaw per scan, with 2% / 0.3° noise |
| CSI | Tx → robot-Rx, 52 subcarriers at 100 Hz; Sionna with depth 5 and 200k rays; 2% receiver noise |

Each mission has two runs:

1. **Mapping run (calibration).** The building is empty. The robot drives the route, stops 8 s at each
   stop to record that stop's empty CSI, then returns to its dock.
2. **Patrol.** The person is present. The robot repeats the route and stops 10 s at each stop. Stop
   poses repeat with **3 cm** error, as a real robot's would.

**Physics measured in this scene.** A person changes the Tx → robot-Rx CSI by:

* 7–28% in the robot's room;
* about 17% when standing on the link;
* about 0 when in another room away from the link, even with 10⁶ rays and diffuse scattering.

Two reasons:

* Each box wall costs two ray interactions (in and out).
* The simulated "human" is a **wooden box**, which Wi-Fi passes through much more easily than a body.

Through-wall CSI sensing is therefore weak in this simulation, probably weaker than in reality.

---

## 3. LiDAR SLAM (`slam/scan_matching_slam.py`)

* **BreezySLAM failed here.** `lidar_slam.py`'s BreezySLAM lost track in this corridor-and-office
  window: 0.7–1.7 m mean pose error whatever the angle convention or odometry sign, and worse
  (up to 4.4 m) with a narrower search.
  The simulated scans themselves are exact: 100% of the points land within 8 cm of a mapped obstacle
  at the true pose.
* **The replacement** is a small, transparent SLAM:
  * wheel-odometry prediction;
  * correlative scan-to-map matching: an exhaustive ±0.2 m / ±4° search scored against a likelihood
    field, then a sub-cell refinement;
  * a log-odds occupancy grid at 5 cm.
* **Input** is exactly what an RPLIDAR plus wheel encoders give: clockwise angles in mm, forward mm and
  counter-clockwise yaw.
* **Accuracy** over the mapping runs: **1.2–3.3 cm mean pose error** (3.4–9.4 cm at the 95th percentile).

Two bugs found and fixed along the way:
* The cell rule for writing returns into the map and for scoring them differed by half a cell, which
  caused drift.
* The simulated robot jumped from the end of the mapping run back to its start without driving there.

---

## 4. The runtime pipeline (`slam/robot_rx_slam.py`)

Every LiDAR scan (5.5 Hz):

1. **SLAM** updates the robot pose and the live map.
2. **Finding a person with LiDAR.** Scan points that fall in free space of the *mapping-run* map are
   dynamic: known free, and at least 0.25 m from any obstacle. Points within 0.35 m of each other are
   grouped, and a group under 0.9 m across is a person. It is confirmed when seen in 2 of the last
   3 scans.
3. **Occlusion tracker** (where can the person be?), a Bayes filter over 0.5 m floor cells:
   * seen by LiDAR → the belief collapses to the measured position (σ 0.3 m);
   * not seen → it spreads at walking speed (0.9 m/s), and every cell LiDAR can currently see is
     ruled out (negative information).
4. **CSI while stopped.** Every 0.25 s, on the last 4 s of Tx → robot-Rx CSI, with that stop's
   empty reference:
   * the **3DO presence network** (`3do_presence.pt`);
   * the **multi-link detector** (`domain_presence_erm.pt`, used here with one link);
   * the same **fusion filter**, giving "Human (final)".
   * The **motion test** (`calibration_motion`, also used for calibration) must exceed 1.3. Empty
     4 s windows never exceeded 0.84.

   The motion test removes false alarms caused by stopping 3 cm away from where the reference was
   recorded: multipath fading shifts the CSI level, and the detectors read that shift as a person.
5. **Fusion → status and distance:**

| Status | When | Position / distance |
|---|---|---|
| **LoS** | LiDAR sees the person | LiDAR position; distance = robot → body centre |
| **NLoS (csi)** | Stopped; CSI "Human (final)" ≥ 0.5 **and** motion > 1.3; LiDAR sees nobody | Occlusion tracker; distance = expected robot → person distance |
| **NLoS (tracked)** | LiDAR lost the person ≤ 5 s ago and the tracker's estimate is within 2.5 m spread | Occlusion tracker |
| none | Otherwise | – |

**Calibration** is part of the pipeline. Every stop's empty reference is motion-checked
(`MOTION_LIMIT` 2.0), and a stop that fails is excluded from CSI decisions. In the missions the
ratios were 0.77–0.95, so all passed.

**Display.** The live SLAM map is resampled around the robot, so the robot is always at (0, 0).

* `--frame map` keeps the map axes; `--frame heading` turns the view so the robot faces up.
* The view shows:
  * the LiDAR scan and the robot's path;
  * the Tx and the Tx → robot link;
  * the person found by the pipeline (green = LoS, red = NLoS, with the distance);
  * the true person, for comparison;
  * the tracker's NLoS heat.
* Below the map: the 3DO, detector and "Human (final)" curves. They are drawn only while stopped,
  because CSI is paused while driving.
* On the right: pipeline versus ground truth.

---

## 5. Results

There are three missions: development (seed 1), a new route and walk in the same window (seed 2),
and the northern offices (seed 3). Settings were chosen on the development mission only.

| Measure | Development | Test (new route) | Test (north) |
|---|---:|---:|---:|
| SLAM pose error (mean) | 2.3 cm | 3.3 cm | 1.2 cm |
| Share of time the person is in LoS | 35% | 27% | 28% |
| Person seen by LiDAR when in LoS (≤ 10 m) | 93.3% | 92.9% | 92.5% |
| False LiDAR people | 0.6% | 0.5% | 0.3% |
| **LoS distance error (median)** | **6.6 cm** | **6.8 cm** | **6.8 cm** |
| NLoS time reported as NLoS | 33% | 24% | 24% |
| ↳ from the lost LiDAR track | 31% | 24% | 24% |
| ↳ from CSI while stopped (share of stopped NLoS time) | 13.5% | 0.6% | 0% |
| **NLoS distance error (median)** | **0.47 m** | **0.46 m** | **0.47 m** |
| NLoS position error (median) | 1.02 m | 1.08 m | 1.01 m |
| LoS/NLoS label correct when a person is reported | 94% | 96% | 98% |
| False report while stopped, nobody present | 0% | 0% | 0% |
| False report, nobody present (any time) | 0% | 0% | 25% |

The 25% in the north mission comes from the 5 s "tracked" hold. In the simulation the person vanishes
instantly when leaving the area, so the tracker keeps reporting them behind the wall for up to 5 s.
A real person walks out through a door.

### Tried and rejected (numbers from the development mission, NLoS reports)

| Idea | Distance error | Position error | Decision |
|---|---:|---:|---|
| Room-trained cell scorer (`domain_localizer.pt`) on the building map | 3.68 m | 8.79 m | rejected: worse than uniform (1% of its mass within 2 m of the person, against 9.6% for uniform); its room-scale features do not transfer to a multi-room building |
| Uniform over cells LiDAR cannot see | 1.79 m | 3.41 m | baseline |
| Tx–Rx ellipse prior (σ 1–2 m) | 4.6–5.3 m | 5.9–6.0 m | rejected |
| Weighted by distance to robot or Tx (λ 2–6 m) | 2.1–3.3 m | 4.0–5.0 m | rejected |
| **LiDAR track + occlusion tracker** | **0.80 m** | **1.55 m** | adopted (0.46–0.47 m in the final fused runs) |
| CSI without the motion test | – | – | rejected: 41% false reports at empty stops in the second mission |

---

## 6. Limitations

* **Simulated physics.** The "human" is a rigid wooden box, there's no diffuse body scattering, and the
  depth-5 ray limit makes through-wall CSI sensing much weaker than real bodies would. On hardware,
  NLoS sensing by CSI is likely better but must be measured.
* **CSI senses only while stopped,** and only motion. A person standing still behind a wall is not
  sensed.
* **NLoS position relies on the LiDAR track.** Long after the last sighting, it can only say "somewhere
  LiDAR cannot see".
* **One Tx.** A second Tx, or the robot stopping at more places, would give more links.
* **No live ingestion yet.** There is no ESP32 or RPLIDAR streaming in this script.
  `ScanMatchingSlam.update()` already takes real RPLIDAR scans and odometry. The ESP32 stream would feed
  the same per-stop windows.

---

## 7. Commands (PowerShell, project root)

```powershell
# One command: render the three missions, run them, open the viewer
powershell -ExecutionPolicy Bypass -File .\scripts\run_robot_rx_pipeline.ps1 -Gui

# 1. Simulate a mission (S3DIS window, route, person, LiDAR, odometry, Sionna CSI): about 1-2 min
python -m simulation.s3dis_robot_mission --out datasets/robot_rx/area1_mission.npz
python -m simulation.s3dis_robot_mission --seed 3 --window -21.6 27 -8 41 --tx -14.6 34.5 --out datasets/robot_rx/area1_north_s3.npz

# 2. Live robot-centred viewer (robot at 0,0); --frame heading = robot faces up; --speed draws every n-th scan
python slam/robot_rx_slam.py --mission datasets/robot_rx/area1_mission.npz
python slam/robot_rx_slam.py --mission datasets/robot_rx/area1_mission.npz --frame heading --speed 3

# 3. Metrics + per-scan CSV without the viewer
python slam/robot_rx_slam.py --no-gui --mission datasets/robot_rx/area1_mission.npz --out slam_out/robot_rx/area1_mission
```

Each run writes `metrics.json` and `timeline.csv`. The CSV has one row per scan with: time, stop,
robot pose, status and source, estimated position and distance, the CSI belief and motion ratio,
and the ground truth (position, distance, LoS).

---

## 8. Drive it yourself (`slam/robot_rx_pygame.py`, recommended)

```powershell
python slam/robot_rx_pygame.py
```

The pygame version is a real game loop: smooth keyboard driving and no freezes. Sionna runs in a separate worker
process, so ray tracing can never block the window. `+`/`-` zoom, and Esc quits. The older matplotlib version
(`slam/robot_rx_interactive.py`) still works, with matplotlib's own shortcuts disabled.

Click the window, then:

| Key | Action |
|---|---|
| W/S | drive forward / back |
| A/D | turn |
| Space | stop and sense CSI (about 4.5 s of CSI is ray-traced; the clock slows for roughly 15 s while Sionna works) |
| P | person leaves / returns |
| T | show / hide the true person |
| H | heading-up view |
| Q | quit |

What runs live:

* LiDAR SLAM and LiDAR person detection (**LoS**, with distance), continuously while you drive.
* The occlusion tracker (**NLoS tracked**), continuously.
* CSI (**NLoS csi**) on demand: the robot must be still to sense, and the verdict holds until you move.

The floor plan stands in for the map of an earlier empty mapping run, and the empty CSI reference at
each spot is rendered on demand.

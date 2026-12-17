# Real ESP32 comprehensive validation (protocol prepared; NOT started)

> **Revised 16 Dec 2026.** Empty trials are balanced as 9 straight/TX1, 9 straight/TX2, 9 L/TX1 and 9 L/TX2 per room. QC is fail-closed. All geometry uses the route frame (`../e2_pilots/REAL_ESP32_QC_FIXES.md`).

**When:** run only if the pilot (`REAL_ESP32_PILOT_GUIDE.md`) meets its proceed rule.

**Purpose:** a controlled, reportable test of presence and of learned location discrimination with real hardware, behind real walls, in rooms the models have never seen.

**Constraints:**
- one Tx, one robot-mounted ESP32;
- no calibration or enrollment;
- no empty-room reference at inference;
- no floor plan;
- never-seen participants (every-scan LiDAR audit);
- causal data;
- corrected layout;
- consenting adults under the applicable university research requirements.

## 1. Design

| factor | levels | notes |
|---|---|---|
| Rooms | **≥ 6**, at least 3 wall types (plasterboard, brick, concrete) | building-level separation: rooms are grouped by building for every split |
| Routes | straight 3-stop, and L-shaped 3-stop (s1 → c → s3′, 90° at c) | equal legs (1.2 m), equal listening time (3 × 10 s), comparable travel |
| Positions | **8 per room**: 4 along-route mirrored, 4 perpendicular (left/right where geometry allows), \|y\| 1.5–4 m, at least 0.5 m from walls | varied distances; diagrams in `room.json` |
| Activities | B (seated breathing) and L (standing, breathing with small weight shifts) | read from a card |
| Tx placements | TX1 (robot side) and TX2 (target side), alternated across repetitions | positions measured to ±5 cm |
| Repetitions | 2 per (position, activity, route) | randomized order (`plan_trials.py --protocol full`) |
| Disturbances | 25% of trials: a fan or a passer-by **on the robot side** | realism for false alarms |
| Participants | ≥ 4 different adults across rooms; ≥ 2 per room where possible | never trained on (models are simulation-trained) |

**Volume**
- Per room: 8 × 2 × 2 × 2 = **64 occupied** and **36 empty** = 100 trials, about **1.9 h** at 70 s per trial, plus about 1 h of setup.
- Total: about **600 trials**, about 12 h of recording plus about 6 h of setup, over **3 days**.

## 2. Sample sizes and uncertainty

**False alarms (empty trials)**

| empties | 95% Wilson interval at a true 5% rate |
|---|---|
| 40 | 1.4–16.5% |
| 100 | 2.2–11.2% |
| **216 (6 rooms × 36)** | **2.9–8.9%** |
| 300 | 3.1–8.1% |

- Clustering by room inflates variance: design effect 1 + (m − 1)·ICC ≈ 1.7–2.75 for ICC 0.02–0.05.
- 216 empties is therefore about the minimum for a ±3–4 point estimate. **Report cluster-bootstrap intervals by room.**

**Recall (384 occupied trials at a true 0.90):** 95% interval 0.87–0.93 (before clustering).

**Location discrimination (pairs).**
- Per room: 64 occupied trials give 16 mirrored pairs per route.
- Across 6 rooms: 96 pairs per route.
- Detecting 0.65 vs 0.50 pair accuracy with a cluster bootstrap over 6 rooms is **marginal**. Six rooms answer "is there within-scene information?" (strongly) and give a first, descriptive cross-room estimate. A definitive cross-room claim needs ≥ 12 rooms.

## 3. Data, directory structure, metadata

```
study/
  <room>/room.json            geometry in the ROUTE frame (stops_route, positions_route, tx_route), walls, channel, firmware, photos
  <room>/plan.csv             randomized trials (seeded)
  <room>/sessions/<trial>/    session.json, csi_raw.npz (raw ints + host t), lidar_raw.npz, odom.npz, events.json,
                              qc.json, windows.npz (3 x [1000, 52] complex, corrected layout, 100 Hz)
  consent/                    paper forms, stored separately and offline (never in the dataset)
```

**Session metadata** (`session.json`, schema `kiroshi_real_esp32_session_v1`):
- room, the trial row (kind, position, activity, route, tx, rep, disturbance), room geometry;
- start time, ports, operator, parsing layout.

**Ground truth**
- Person positions are tape marks in the route frame (`room.json: positions_route`). QC converts them to the robot's start frame.
- Activity and disturbance labels come from the plan.
- Never-seen status comes from `qc.json`.

## 4. Quality control

`qc_session.py` runs after every trial (thresholds in the pilot guide, §5):
- CSI row length and layout sanity;
- 3 × 10 s windows;
- ≥ 80 Hz;
- **never seen on every LiDAR scan**;
- impairment statistics reported against the simulator.

Failed trials are repeated in new folders. Nothing is overwritten.

## 5. Evaluation plan (implemented later on approval; CPU unless retraining)

| analysis | method | split | metrics |
|---|---|---|---|
| Presence | B3c-style Wi-Fi-only network trained **only on simulation** (retrain with saved weights), applied unchanged; thresholds from *other buildings'* empty trials | leave-one-building-out | recall at the calibrated threshold, actual false alarms, PR-AUC, ROC-AUC; by wall, activity, route, Tx, disturbance |
| Location discrimination within scene | learned side / perpendicular models (AM1 dynamic stream; E2-0 best architecture), trained on one repetition and tested on the other, same room | within room | pair accuracy, CI by room |
| Location discrimination across rooms | the same models trained on simulation, plus optional real training rooms, tested on held-out buildings, with occupancy-matched shuffled CSI | leave-one-building-out | pair accuracy, gain over shuffled CSI, cluster CI |
| 2D localization (only if the above is positive) | heatmap model with map-only and shuffled controls | leave-one-building-out | median / P90 error, gain over map-only. **Within 2 m is never used alone.** |
| Route effect | straight vs L on the same positions | paired by position | difference in pair accuracy |
| Sim-to-real | impairment statistics; dynamic-stream energy; representation probes (`cpu_representations.json` features) | — | descriptive |
| Proximity diagnostic | near-stop modulation energy | — | descriptive only; never a stopping rule |

The evaluation code would convert `windows.npz` to the E1 feature format (`e15_lab` loaders) so the simulation-trained models run unchanged.

## 6. What this study can and cannot show
- **Can show:**
  - real presence performance in unseen rooms;
  - whether real CSI separates marked positions within a scene;
  - whether the L-route helps;
  - a first look at cross-room transfer.
- **Cannot show:** generalization to many building types with 6 rooms. Treat cross-room results as exploratory unless ≥ 12 rooms are recorded.

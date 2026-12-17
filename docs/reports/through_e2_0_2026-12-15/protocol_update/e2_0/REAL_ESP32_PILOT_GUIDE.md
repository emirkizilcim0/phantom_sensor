# Real ESP32 pilot: step-by-step guide (prepared, NOT started)

> **Revised 16 Dec 2026.** QC is now fail-closed (see `../e2_pilots/REAL_ESP32_QC_FIXES.md`), all geometry uses the route frame, and empty trials are balanced over route × Tx.

**Purpose.** In about one day, find out whether real ESP32 CSI behind a wall contains location-dependent information of the kind the simulator produces. That decides whether the comprehensive study (`REAL_ESP32_FULL_VALIDATION.md`) is worth doing.

This is a **feasibility pilot**. It makes no localization claim and is not a real-world reliability estimate.

**Constraints kept**
- 1 transmitter, 1 robot-mounted ESP32 receiver.
- No calibration and no floor plan.
- **No empty-room reference at inference.** Empty trials are used only for false-alarm evaluation and allowed training/validation.
- Participants are never seen by the LiDAR (audited on every scan).
- Causal robot data.
- Corrected CSI byte layout.

## 0. Before anything: approvals and ethics
- **Participants.** Consenting adults (≥ 18), with written informed consent: CSI, LiDAR and timestamps only; no camera, no audio. They can withdraw at any time, and their data are deleted on request.
- **Data handling.** Participant IDs are codes (S01, S02, …), never names. Store data on the project D: drive.
- **University requirements.** Check your university's research-ethics requirements for human-participant studies and obtain approval if required, **before recruiting**. I cannot decide whether approval is needed.
- **Safety.** The robot moves at ≤ 0.4 m/s with an operator present and an emergency stop within reach. Participants stay behind the wall, away from the robot's path.

## 1. Hardware and firmware checklist

| item | check |
|---|---|
| ESP32 Rx firmware | CSI callback printing the bracketed integer list (as `models/human_presence.SerialCsiSource` expects), 921,600 baud. Note the firmware commit and IDF version in `room.json`. |
| Channel / bandwidth | Fixed 2.4 GHz channel (the simulator uses 2.462 GHz, channel 11), 20 MHz, L-LTF. Record the channel. |
| Tx | Laptop or ESP32 Tx at about 100 packets/s, fixed position, never moved during a room's session. Record the Tx model. |
| Antennas | Same orientation for all trials; photograph the mounting |
| Rx mount | Rigid, on the robot, at about 0.3–0.5 m height (record it) |
| LiDAR | RPLIDAR on its usual port, running at about 5.5 Hz |
| Odometry | Optional (`--odom`). It improves the never-seen audit. |
| Clock | One host laptop timestamps all streams (`time.time()`) |
| Layout | Offline parsing uses **'espressif'** (verified on 3DO/HALOC; `models/csi_datasets.csi_layout`). The installed `robot_live.py --record` stores legacy-layout amplitude only, so **do not use it for this study**. |

**Compatibility.**
- The study scripts (`scripts/real_esp32/`) reuse the project's `RPLidarScanSource`, `parse_csi_row` and `ScanMatchingSlam` **without modifying them**.
- No installed model runs during recording.
- Nothing in `slam_out/` is overwritten.

## 2. Room setup (per room)

```
            target room (behind the wall)                    marked positions (route frame, metres)
     P1(-1.2, -2.0)      P2(+1.2, -2.0)                       P1/P2 and P3/P4 are mirrored ALONG the route
     P3(-1.2, -3.5)      P4(+1.2, -3.5)                       (adjust to the room: |y| 1.5-4 m, >= 0.5 m from walls)
 ===================== wall =====================
      s1 (-1.2, 0) ---- c (0, 0) ---- s3 (+1.2, 0)            straight route (robot side)
                         |
                       s3' (0, +1.2)                          L-route: s1 -> c -> s3' (same 2 legs of 1.2 m)
      TX1 at a measured position on the robot side or in the target room
```

- **Frames (revised 16 Dec 2026).** Tape-mark s1, c, s3 and s3′, plus the person positions. **All geometry is recorded in the ROUTE frame**: origin at c, x along s1 → c → s3, y to the left. The robot starts at s1 facing c; `qc_session.py` converts route → start frame (start = route − s1) for the LiDAR audit.
- **room.json** (`study/<room>/room.json`) holds `stops_route`, `positions_route` and `tx_route` (all route frame, metres), plus wall material and thickness, channel, firmware and photographs. A template is in `slam_out/v6/e2_pilots/REAL_ESP32_QC_FIXES.md`.
- **Leg length.** 1.2 m, the median E1 leg. E1 legs range from 1.0 to 2.0 m.

## 3. Pilot size and duration (per room; 2 rooms)

| factor | levels |
|---|---|
| positions | 4 (two mirrored along-route pairs) |
| activity | B = seated, normal breathing · L = standing, breathing with small weight shifts |
| route | straight and L-shaped (equal listening time: 3 × 10 s; equal leg lengths) |
| Tx | TX1 (one placement in the pilot) |
| repetitions | 3 |
| occupied trials | 4 × 2 × 2 × 3 = **48** |
| empty trials | **20**, both routes |
| disturbances | 25% of trials, drawn at random: a fan running or a person walking on the **robot side**. Visible people are not targets; their LiDAR returns are excluded from the hidden-person audit only if they are > 1 m from the marked position. |

**Timing**
- 68 trials × about 70 s (39 s mission plus reset) ≈ **1.3 h per room**, plus about 45 min of setup.
- About **4.5 h for 2 rooms**, with 1–2 participants per room.

**False-alarm precision is limited in the pilot.**
- 40 empty trials over 2 rooms: at a true 5% rate, the 95% Wilson interval is **1.4–16.5%**.
- That is enough to detect a gross problem, **not** to estimate the rate.
- (For reference: the previous plan's 6 empties per room give 0–39%.)

## 4. Commands

**Plan (once per room)**
```powershell
python scripts/real_esp32/plan_trials.py --protocol pilot --room R01 --seed 1501 --out study/R01/plan.csv
```

**Each trial, in plan order**
```powershell
python scripts/real_esp32/record_study.py --room R01 --trial T001 --plan study/R01/plan.csv --lidar COM3 --csi COM4 --out study/R01/sessions
```

**Operator keys**

| key | when |
|---|---|
| `s` | robot stopped at a stop, start the 10 s listening |
| `e` | end listening (or press it after 10 s) |
| `d` | driving |
| `q` | trial finished |
| `x` | abort; the trial is kept and flagged, then repeated at the end |

**Mission sequence:** listen at s1 → drive to c → listen → drive to s3 (or s3′) → listen.

**Quality control, immediately after each trial**
```powershell
python scripts/real_esp32/qc_session.py study/R01/sessions/T001
```

Repeat any trial whose `qc.json` says `"pass": false`. **Never overwrite**: a repeated trial gets a new folder `T001_r1`.

## 5. Quality-control thresholds (`qc_session.py`)

| check | pass |
|---|---|
| CSI row length | ≥ 118 values in > 99% of rows |
| Espressif layout sanity | null-subcarrier bytes zero in > 95% of 128-value rows |
| Listening windows | exactly 3, each 9.5–10.5 s |
| Packet rate per window | ≥ 80 Hz |
| **Never seen** | on **every** LiDAR scan from the first listening start to the last listening end, fewer than 3 returns within 0.35 m of the marked hidden position (poses from `ScanMatchingSlam`). **Fail-closed (16 Dec):** missing LiDAR, a missing target or an incomplete audit is a FAIL. |
| Reported, not gated | median I/Q magnitude, per-packet gain jitter, AGC level-shift rate, gaps > 50 ms, LiDAR rate. Compared with the simulator's `esp32_impairments.json`. |

The QC script was tested on a synthetic session built from a simulated render through the same raw-row format. All checks passed, and the CSI round trip was exact (maximum difference 0.0).

## 6. Pilot analyses, and when to proceed

All analyses run on CPU and use learned models. Physics is used only for diagnostics.

| # | analysis | what it shows | proceed signal |
|---|---|---|---|
| 1 | Impairment statistics vs simulator | Sim-to-real gap in noise, AGC and quantization | Reported (no gate) |
| 2 | Presence: B3c-style network retrained on simulation with saved weights, then applied unchanged; threshold from the *other* room's empties | Whether simulated presence transfers | Recall CI clearly above the false-alarm CI |
| 3 | **Within-scene location discrimination**: learned side model, leave-one-repetition-out, same room (AM1 dynamic input and the representation probes of `cpu_representations.json`) | Real CSI separates marked positions within a scene | Pair accuracy CI > 0.5 |
| 4 | Route effect: the same analysis per route shape | L vs straight | Descriptive |
| 5 | Proximity diagnostic (near-stop dynamic energy) | Whether real data show a distance-consistent cue that the simulator lacks (49.6%) | Descriptive only; **not a stopping rule** |
| 6 | Cross-room (2 rooms): train in one, test in the other, with shuffled CSI | First look at transfer | Descriptive (n = 2 rooms) |

**Decision rule**
- **Proceed** to the full study if analysis 3 shows within-scene discrimination (CI > 0.5) for at least one route shape.
- **Also proceed** if analysis 5 differs clearly from the simulator, which would mean the simulator is unrepresentative.
- **If neither:** real single-link CSI does not even separate positions within a scene. Report that and keep presence as the deliverable.

**Weights note.** E1.5's B3c saved **predictions only**, no weights. Analysis 2 therefore needs a retrain of B3c with checkpoint saving (about 2 GPU-min). That retrain is **not** part of the current authorization.

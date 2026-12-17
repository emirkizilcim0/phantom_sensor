# Real ESP32 localization pilot v2: operator procedure (print this)

**Do not start before:**
1. university ethics clearance for human participants;
2. signed consent from every participant;
3. the **on-site rehearsal** (§6) has passed.

**Placeholders** are written `<LIKE_THIS>`.

## 1. Hardware

| # | item | notes |
|---|---|---|
| 1 | **ESP32 receiver (Rx)** on the robot: ESP32-WROOM-32 or ESP32-S3 dev board running Espressif **esp-csi `csi_recv`** (prints `CSI_DATA,...,"[...]"` lines), 921,600 baud | Rigid mount, antenna vertical, height ≈ 0.80 m. Note the firmware commit. |
| 2 | **Transmitter (Tx):** a second ESP32 running **esp-csi `csi_send`** at **100 packets/s**, channel 11, 20 MHz (or the project laptop Tx, if it can hold 100 Hz) | Fixed on a stand at ≈ 1.30 m, never moved within a room |
| 3 | **RPLIDAR A1** on the robot, USB | The study recorder logs every scan |
| 4 | **Robot base** that can drive straight 1.2 m legs and turn 90° on the spot (teleoperated is fine) at ≤ 0.4 m/s | Optional wheel odometry on serial (`ODOM <mm> <deg>` lines) improves the visibility audit |
| 5 | Laptop with the project environment; 2–3 USB ports (or a powered hub); power bank or mains | About 0.5 GB free disk per room (§7) |
| 6 | Tape measure **and** laser distance meter; floor tape in two colours; marker | Survey to ±5 cm |
| 7 | Chair (activity B); printed plan (`plan.csv`); stopwatch | |
| 8 | Small electric fan (disturbance trials) | The same fan in all rooms |
| 9 | Second person for "passerby" trials; operator; 1–2 participants | The same operator and passerby throughout a room |
| 10 | Consent forms, participant code sheet (stored separately, offline) | |

## 2. Floor layout (route frame: origin = centre stop c, x = driving direction, y = left)

```
                 (robot side)                         TX1 on stand, e.g. (+3.0, +1.0), 1.30 m high
     s1 (-1.2, 0) ------ c (0, 0) ------ s3 (+1.2, 0)     straight route
                         |
                         s3' (0, +1.2)                    L route (90-degree LEFT turn at c)
 =================== separating wall (y ~ -1.0 ... -1.5) ===================
        P1 (-2.2,-2.0)   P2 (-0.8,-2.2)   P3 (0.8,-2.0)   P4 (2.2,-2.3)        (hidden side)
        P5 (-2.0,-3.6)   P6 (-0.6,-3.8)   P7 (0.9,-3.5)   P8 (2.3,-3.9)
```

**Rules for the marks**
- Example coordinates only; adapt them to the room.
- 8 marks, ≥ 0.8 m apart; they must span both x (about ±2.5 m) and depth (about 1.5–4 m).
- Each mark ≥ 0.5 m from walls and furniture. Seated (B) or standing (L) on the mark, the person must be **invisible to the LiDAR** from every robot pose (QC checks every scan).

**Robot stops**
- Tape s1, c, s3 and s3′. The robot **always starts at s1, facing c**.
- Leg length is `leg_m` (default 1.2 m).

**Survey**
- Measure every mark, stop and TX1 in the route frame.
- Enter them in `rooms/<R>/room.json` (template: `ROOM_TEMPLATE_R01.json`). Photograph the layout.

## 3. One-time software setup (PowerShell, from the project folder)

**Set the study path once per PowerShell session:**
```powershell
$STUDY = "D:\kiroshi_study_v2"
```

**Create the room folders:**
```powershell
New-Item -ItemType Directory -Force "$STUDY\rooms\R01","$STUDY\rooms\R02"
```

**Fill in the surveyed room files:**
```powershell
Copy-Item docs\reports\real_esp32_pilot_2026-12-15\ROOM_TEMPLATE_R01.json "$STUDY\rooms\R01\room.json"
```
```powershell
Copy-Item docs\reports\real_esp32_pilot_2026-12-15\ROOM_TEMPLATE_R02.json "$STUDY\rooms\R02\room.json"
```
Edit both `room.json` files with the surveyed values. All `<...>` placeholders must be replaced.

**Freeze the plans.** Each plan is written once and never overwritten:
```powershell
python scripts\real_esp32_v2\pilot.py plan --study $STUDY --room R01 --seed 2101
```
```powershell
python scripts\real_esp32_v2\pilot.py plan --study $STUDY --room R02 --seed 2102
```
Print `$STUDY\rooms\R01\plan.csv` and `$STUDY\rooms\R02\plan.csv`.

## 4. Before each session: checklist
- [ ] Tx on its marked stand, powered, sending 100 Hz on channel 11; never touch it during the room.
- [ ] Rx and LiDAR connected; note the COM ports (Device Manager): CSI `<COM_CSI>`, LiDAR `<COM_LIDAR>`, odometry `<COM_ODOM>` (optional).
- [ ] Robot at **s1, facing c**; the area clear; the passerby and fan ready (out of the hidden room).
- [ ] Participant briefed: sit or stand on the mark, face the wall, breathe normally (B) or breathe with small weight shifts (L); no phone use; stay until told.
- [ ] Show the next trial:
  ```powershell
  python scripts\real_esp32_v2\pilot.py status --study $STUDY --room R01
  ```

## 5. Every trial (about 70 s)
1. Read the NEXT line from `status`: trial id, kind, mark, activity, route, disturbance. Set the scene:
   - **occupied:** the participant goes to the mark, with the posture for the activity;
   - **empty:** nobody hidden;
   - **visible_passerby:** nobody hidden, and the passerby walks slowly back and forth on the robot side during the trial;
   - **disturbance fan:** the fan on the robot side, running; **passerby:** as above.
2. Start the recorder. Use the **planned** trial id; attempts are numbered automatically:
   ```powershell
   python scripts\real_esp32_v2\pilot.py record --study $STUDY --room R01 --trial <T###> --operator <OP> --participant <S##> --heading-deg <deg> --posture <seated|standing> --lidar <COM_LIDAR> --csi <COM_CSI>
   ```
   Add `--odom <COM_ODOM>` if odometry is available.
3. Type the keys, each followed by Enter, in this order:
   1. `b`: begin mission (robot still at s1).
   2. `s`: start listening. Wait **10 s** by stopwatch, robot completely still. Then `e`.
   3. `d`: drive to c (≤ 0.4 m/s). Stop and wait about 1 s. Then `s`, wait 10 s, `e`.
   4. **straight route:** `d`, drive to s3, stop, wait about 1 s.
      **L route:** `t`, turn 90° left on the spot, then `d`, drive to s3′, stop, wait about 1 s.
   5. `s`, wait 10 s, `e`.
   6. `q`: finish and save.
4. Anything wrong (robot moved while listening, the person was seen, a wrong mark, an interruption): type `x` and then `q`. The attempt is kept and will fail QC. Simply **record the same planned trial again**.
5. Run QC immediately:
   ```powershell
   python scripts\real_esp32_v2\pilot.py qc --study $STUDY --room R01 --attempt <ATTEMPT_ID_PRINTED_BY_RECORDER>
   ```
   On FAIL, read the problem, fix the cause and re-record the same trial id.
6. Participant breaks: at least every 15 trials, and between blocks. Between blocks, everyone leaves the room (the reset).

**After block 1:** check QC and timing **only**. Use `status`, the QC ledger at `$STUDY\qc\R01\ledger.jsonl`, and the attempt durations. **Do not look at, compute or change anything based on accuracy.**

## 6. On-site rehearsal (separate study folder; before the real study)

**Use a separate folder.** Rehearsal data never enter the main analysis.
```powershell
$REH = "D:\kiroshi_study_v2_onsite_rehearsal"
```

**Plan.** Use the real `room.json`, copied to `$REH\rooms\R01\`:
```powershell
python scripts\real_esp32_v2\pilot.py plan --study $REH --room R01 --seed 9001 --scale rehearsal
```

**Record a small set.** Pick from `plan.csv`:
- 1 straight and 1 L route;
- at least 2 well-separated marks (for example P1 and P8);
- 1 `empty` trial.

**Deliberately fail one attempt** (type `x` mid-trial), then re-record that trial as the **retry demonstration**.

**QC everything:**
```powershell
python scripts\real_esp32_v2\pilot.py qc-all --study $REH --room R01
```

**Verify in the QC files** (`$REH\qc\R01\*.json`):

| check | where to look | expected |
|---|---|---|
| layout | `null_byte_zero_fraction` | > 0.95 |
| packet rate | `coverage` | ≥ 80 Hz per window |
| ESP32 timestamps | `esp_local_step_us_median` | ≈ 10,000 µs |
| LiDAR | `lidar_rate_hz` | ≈ 5.5 |
| LiDAR drops | `lidar_possible_drops` | 0 |
| measured stops | `stop_poses_route` | match the plan within 0.30 m |
| visibility | `visibility_audit.scans_failing` | 0 |
| storage | attempt folder size | per attempt |

If any check fails repeatedly, **stop** and fix the hardware or setup before the real study.

## 7. Storage and duration
- **Storage per attempt:** about 1.5–2.5 MB (raw CSI gz plus LiDAR plus odometry; see the rehearsal measurement in `SYNTHETIC_REHEARSAL_RESULTS.md`).
- **Per room:** about 130 attempts including about 10% retries, so about **0.2–0.35 GB** raw, plus small processed files. Back up `$STUDY` to a second drive after each session.
- **Time per room:**
  - 116 trials × about 70 s ≈ 2 h 15 min of recording;
  - plus about 45 min of setup and survey;
  - plus breaks, block resets and retries;
  - **≈ 3.5–4 h per room**.
- **Two rooms:** about 1 day each.

## 8. After both rooms (analysis is frozen; run once)

**Build the primary dataset (no Tx pose):**
```powershell
python scripts\real_esp32_v2\pilot.py dataset --study $STUDY --rooms R01 R02 --name main
```

**Build the secondary dataset (surveyed Tx pose):**
```powershell
python scripts\real_esp32_v2\pilot.py dataset --study $STUDY --rooms R01 R02 --name main_tx --tx-known
```

**Evaluate the primary dataset (decision):**
```powershell
python scripts\real_esp32_v2\pilot.py evaluate --study $STUDY --dataset main --out results_main
```

**Evaluate the secondary dataset:**
```powershell
python scripts\real_esp32_v2\pilot.py evaluate --study $STUDY --dataset main_tx --out results_main_tx
```

The report is `$STUDY\results_main\REPORT.md`. The decision is the `DECISION_RULES.md` verdict on `results_main`.

# First tests on the real robot

Everything until now was simulated. This is the plan for the first real recordings, in order. Each step
says what to run, what to look for, and what to do if it fails. Tool: `slam/robot_live.py` (live run,
recording, replay, format check).

## 0. Hardware and setup

| Part | Where | Note |
|---|---|---|
| RPLIDAR | on the robot, scanning at about **leg height (~0.2 m)** | the person detector was trained on legs at this height |
| ESP32 receiver (Rx) | on the robot, USB to the laptop | streams CSI lines with a bracketed list of integers |
| ESP32 transmitter (Tx) | fixed in the building, any spot | about 100 packets per second |
| Wheel odometry | optional, USB serial | lines `ODOM <total mm> <total deg>` (see the tool's help) |

**Measure one thing before each run:** where the Tx is, seen from the robot's start pose. Put the robot down,
then measure X = metres straight ahead to the Tx and Y = metres to the left (right = negative). That is the
only prior knowledge the system gets.

Find the serial ports: Windows Device Manager -> Ports (COM3, COM4, ...).

## 1. Check each sensor alone (first day, ~30 min)

```powershell
python slam/robot_live.py live --lidar COM3 --tx 4.0 1.5 --view --record sessions/t0_lidar_only
python slam/robot_live.py live --lidar COM3 --csi COM4 --tx 4.0 1.5 --record sessions/t0_wifi
python slam/robot_live.py check sessions/t0_wifi
```

- **LiDAR:** drive slowly around one room. The map in the window must look like the room, without double walls.
  In clear air the cleaner should remove almost nothing (the status line says "cleaner removed 0-2%").
- **Wi-Fi:** let `check` confirm **52 subcarriers** and **at least 50 packets per second** (100 is best).
  If the subcarrier count or order differs from the 3DO / HALOC format, the Wi-Fi network will not work: fix the
  firmware output or the parser (`models/csi_datasets.parse_csi_row`) first.
- **Wi-Fi sanity:** robot still, nobody around for 30 s, P(person) should stay low; then someone walks between
  the robot and the Tx: it should rise within ~4 s.

## 2. The test runs (each 2-3 minutes, all recorded)

Record every run with `--record sessions/<name>` and write down, with the time, where each person was
(a phone video of the room works well). Replay any run later with `python slam/robot_live.py replay sessions/<name>`.

| Run | What happens | What it shows |
|---|---|---|
| T1 empty | robot patrols, nobody in the building | false alarms (should stay low) |
| T2 one visible | one person walks in view of the robot | visible person found, position error |
| T3 one hidden | one person walks in the next room; the robot stops 3-4 times for ~15 s | Wi-Fi through the wall, hidden-person estimate |
| T4 two people | one visible, one hidden | counting, visible / hidden labels, identities |
| T5 three people | all walking, coming and going | counting and identity keeping |
| T6 fog (optional) | a fog machine, one visible person | the scan cleaner and detector in real fog |

**Fog machine safety:** it can set off smoke detectors and fire alarms. Ask the building manager first, keep
the room ventilated, and never use real smoke.

## 3. What to compare with the simulation

The same measures as the unseen-room tests: person found when present, false alarms when nobody is there,
visible people found and their position error, hidden people found within 3 m, head count right, and
identity switches. In simulation (one person, clear air): found 64%, false alarms 12%, visible person
found 97% with 6.5 cm error, hidden person within 3 m 27%.

## 4. If the real numbers are much worse: fine-tune on a small real set

The simulator cannot be perfect, so expect some drop. In order of how much it usually helps:

1. **Scan cleaner and detector:** real scans have different noise. Record 10 minutes of normal driving, mark
   the frames where people are visible (the detector's own confident detections, checked by eye), and
   fine-tune the detector the same way as `models/detector_smoke.py` does with simulated scans (start from the
   installed weights, mix in the original data).
2. **Wi-Fi network:** record 5 minutes empty and 5 minutes with someone walking near the link, at a few robot
   positions. Add them to the real data the network already trains on (3DO, HALOC) and retrain
   (`models/csi_presence_free.py`).
3. **Presence, localization, fusion:** needs ground-truth positions over time, so do this last, with a few
   labelled runs; convert them to the build format of `models/multi_frames.py` and fine-tune with
   `--resume` (see the README).

Keep the rule used all along: a fine-tuned model replaces the installed one only if it is better on recordings
it was not trained on.

## 5. Known assumptions to verify

- ESP32 CSI: 52 subcarriers in the 3DO / HALOC order (see `models/human_presence.SerialCsiSource`).
- CSI rate: the system resamples to 100 Hz; below ~50 packets per second walking motion is hard to see.
- LiDAR height ~0.2 m (legs). A much higher LiDAR sees torsos, which the detector has seen less.
- The live pipeline was checked end to end on a simulated mission exported as a recording
  (`export-sim` + `replay`): SLAM error 0.02 m, person reported within 1 m in 63% of the scans where one was
  present, false reports 16% when nobody was there, comparable to the simulator. It has **not** yet run with
  the real devices.

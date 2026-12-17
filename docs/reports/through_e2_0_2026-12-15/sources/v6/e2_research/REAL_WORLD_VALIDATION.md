# Minimal real-hardware spatial feasibility study (protocol; nothing run)

**Purpose.** Find out whether **real** ESP32 CSI behind a wall contains the kind of spatial information the simulator produces, and whether real data show a proximity-consistent cue that the simulator lacks (H10).

This is not a localization claim. It is a sensing check that should come before more simulation investment.

**Constraints**
- One transmitter at a measured position, the laptop or the ESP32 Tx from `docs/REAL_HARDWARE_PLAN.md`.
- One ESP32 receiver on the robot, or on a tripod placed at the robot's three stop marks.
- No camera.
- No empty-room reference used as a model input. Empty recordings are collected **only** to measure false alarms.
- No per-room enrollment for the cross-room part.

## Ethics and safety
- Adult volunteers give written informed consent. They are told what is recorded: CSI and LiDAR only, no images, no audio.
- They may stop at any time.
- Data are stored under participant codes, never names.
- Sessions are short: 30 s per trial, with breaks.
- Check whether your institution's ethics process applies before recruiting. I cannot judge that requirement.

## Setup (per room; 2 rooms minimum, 3 preferred)

| item | specification |
|---|---|
| Wall | one interior wall (plasterboard or brick; record which) between the robot corridor and the target room |
| Route | three stop marks, collinear, 1.2 m apart (the E1 median leg; E1 legs are 1.0–2.0 m), on the robot side; tape marks |
| **Non-collinear** extension | a fourth mark 1.2 m perpendicular from the centre stop (L route). Same listening time per stop. |
| Tx | fixed and measured to ±5 cm in the route frame; two placements per room (robot side and human side), as in E1 |
| Person positions | 8 tape-marked positions behind the wall, at perpendicular distances 1.5–4 m: 4 mirrored along-route pairs (±1.2 m around the centre) and 2 mirrored left/right pairs, if the geometry allows people on both sides |
| Activity | **B**: seated, normal breathing. **L**: standing, breathing with small weight shifts. Participants follow a printed card, not a metronome. |
| Recording | `python slam/robot_live.py live --lidar COM3 --csi COM4 --tx <x> <y> --record sessions/<room>_<tx>_<pos>_<act>_<rep>`. 10 s listening at each stop, the robot driving between stops as in E1. Use the same firmware and channel for all sessions. |
| Repetitions | 3 per (position, activity, Tx); the order is randomized per participant |
| Empty sessions | 6 per room (no person), for false-alarm measurement only |

**Scale.** 8 positions × 2 activities × 2 Tx × 3 repetitions = 96 missions per room. At about 45 s each, that is roughly 1.5 h per room per participant, with 2–3 participants.

## Analyses (CPU; all decisions made by learned models; physics only for diagnosis)

**1. Impairment check (sim-to-real)**
- From the real recordings, compare:
  - packet rate and loss;
  - AGC step rate;
  - per-packet gain jitter;
  - |dlog| noise;
  - the median I/Q magnitude.
- Compare against `esp32_impairments.json`, the values the simulator uses.
- Report each ratio. **Do not re-tune the simulator on test rooms.**

**2. Signal size**
- The per-stop dynamic-stream energy of occupied vs empty sessions.
- Compare with the simulated 0.003–0.015 relative variation.

**3. Within-scene distinguishability (A4 analogue)**
- Train the E1.5 `dyn` side network on two repetitions of a room's pairs and test on the third repetition, same room.
- **Chance = 0.5.**
- A pass shows that the real hardware separates positions within a scene, as the simulator does.

**4. Proximity consistency (the decisive sim-to-real question)**
- Diagnostic: in what fraction of real pairs is the dynamic energy larger at the end stop nearer the person?
- The simulator gives 49.6%.
- Real data well above 0.5, with a cluster CI over rooms × participants, would mean **the simulator under-represents a transferable cue**, i.e. H10 is supported.

**5. Cross-room (only with ≥ 3 rooms)**
- Leave-one-room-out side accuracy of the learned model, with a shuffled-CSI control.
- With only 2–3 rooms this is descriptive, not a claim.

**6. Presence**
- Validation-calibrated recall and the actual false-alarm rate.
- Thresholds are set on the other rooms' empties, never the test room's.

## Decision value

| result | implication |
|---|---|
| 3 passes, 4 ≈ 0.5 | Real hardware resembles the simulator. Along-route side is not transferable with this route. Prioritize route geometry and diversity. |
| 3 passes, 4 ≫ 0.5 | The simulator misses a transferable cue. Fix the body and propagation model (H10) before more rendering. |
| 3 fails | Real ESP32 CSI does not even separate positions within a scene. Localization with this hardware is unlikely; focus on presence. |

**Cost.** No GPU. About 1 day of recording per room; analysis on CPU in under an hour.

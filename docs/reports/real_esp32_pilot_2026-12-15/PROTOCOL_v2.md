# Real ESP32 localization pilot: protocol v2 (FROZEN before any real recording)

**Status.** Frozen 15 Dec 2026. Version `real_esp32_pilot_v2`.

**What this supersedes.** It replaces the 8-position proposal in `../../../slam_out/v6/e2_pilots/FINAL_PILOT_DECISION.md` §6. The older pilot and full protocols (`slam_out/v6/e2_0/REAL_ESP32_*.md`) are kept unchanged for the record. **No real data exist yet.**

**Code:** `scripts/real_esp32_v2/`. Entry point: `python scripts/real_esp32_v2/pilot.py <command>`.

## 1. Question
1. **What does real CSI add when the room is familiar?**
   - Repeatability: familiar marks after a reset.
   - Primary: an unseen mark in a familiar room.
2. **Does anything transfer to a room the model has never seen?** Train on R01, test on R02, and the reverse.
3. **Presence is kept separate.**

This pilot is feasibility evidence: 2 rooms, never a deployment claim.

## 2. Design (per room)

| item | value |
|---|---|
| Rooms | R01 and R02, in **different buildings if feasible**. If both are in one building, label the result "cross-room" only. |
| Transmitter | one fixed Tx (TX1) on the robot side, surveyed in the route frame |
| Receiver | one ESP32 on the robot (Rx height logged) |
| Hidden marks | **8** marks (P1–P8) behind the wall: ≥ 0.8 m apart; spanning along-route (about ±2.5 m) and depth (about 1.5–4 m from the robot line); ≥ 0.5 m from walls and furniture |
| Activities | **B**: seated, normal breathing. **L**: standing, breathing plus small weight shifts. Heading: facing the wall; the actual heading is logged. |
| Routes | **straight**: s1 → c → s3. **L**: s1 → c → s3′ (90° turn at c). Equal legs (`leg_m`, default 1.2 m), the same start pose, 3 × 10 s listening. Actual travel, turn, settling and total times are logged through events. |
| Occupied trials | 96 = **3 independently randomized blocks of 32**; each block covers every mark × activity × route once |
| No-hidden-target trials | 20 (10 per route): 12 `empty` and 8 `visible_passerby` (a person walking on the robot side, nobody hidden), interleaved 6 / 8 / 6 across blocks |
| Disturbances | fan or passerby on the robot side. In each block every mark gets exactly one disturbed trial, rotating activity × route across blocks. Some negatives carry a fan. |
| Repetitions | blocks separated by a reset (participant leaves and returns); ideally one block per session |
| Order | seeded random order per block (`plan.json`: seed, order, SHA-256 of the room and plan). Collection order, participant and settings cannot encode the mark. |
| Time | about 116 trials × 70 s ≈ **2 h 15 min per room**, plus setup, breaks, travel and repeats |

**Leave-two-positions-out swap pairs.** Frozen at planning time from the surveyed marks: the perfect matching of P1–P8 that maximizes the minimum pair separation, with both |dx| and |dy| > 0.3 m where feasible.

## 3. Model inputs: allowed and forbidden

**Allowed inputs**
- Raw CSI up to the decision time: three 10 s windows (100 Hz → AM1 dynamic stream at 25 Hz).
- The robot's **measured** stop poses (ScanMatchingSlam, route frame).
- **Causal online LiDAR occupancy maps**: built only from scans up to the end of each stop, in the route frame.

**Route frame.** Defined by the robot's own plan: start pose plus planned leg, so it is causal.

**Transmitter pose**
- The primary dataset `main` **excludes** the Tx pose.
- At deployment, the Tx position would be known only if the operator places the Tx at a recorded position, or the robot localizes it. Neither is automatic, so the primary model does not assume it.
- A secondary dataset `main_tx` (`--tx-known`) adds the surveyed Tx pose and is compared with the `no_tx` variant.

**Forbidden inputs (enforced)**
- the 8 mark coordinates, the true wall, the hidden position;
- room id, trial number, time of day, participant, activity, block, session or disturbance metadata.

`dataset.py` writes model inputs and labels to **separate files** and asserts an input whitelist. No handcrafted localization score, physics layer or mathematical teacher is used. Geometry is used only for labels, auditing and evaluation baselines.

## 4. Recording and QC (fail-closed; `record.py`, `qc.py`)
- **Raw evidence**
  - Raw ESP32 serial lines are kept verbatim with host timestamps.
  - LiDAR comes from a **study-only reader**: every delivered scan is stored with a sequence number, and errors and reconnects are logged. The deployed two-slot reader is unchanged.
  - Odometry is optional. Operator events: `b s e d t x q`.
- **Attempts**
  - The planned trial id is separate from the immutable attempt id (`T007__a02__<timestamp>`). Folders are created exclusively, never overwritten.
  - **Selection rule (frozen): the first chronological attempt whose QC passes.** All attempts stay in the QC ledger.
- **QC checks.** See the `qc.py` docstring for exact thresholds.
  - raw hashes and plan/room hashes;
  - metadata;
  - event order;
  - CSI format, I/Q layout fixture and null bytes;
  - header channel and ESP32 timestamps;
  - per-window coverage, using **only in-window packets**: ≥ 80 Hz, max gap ≤ 0.10 s, ≥ 60 packets in every second;
  - LiDAR rate, timing gaps (possible drops), reader errors and measurements per scan;
  - SLAM tracking, stillness in each window, measured stop order and position against the plan;
  - **every-scan visibility audit**.
- **Outputs**
  - Processed windows are written **only on PASS**, carrying the raw hashes. Stale files are removed, and the dataset builder re-verifies processed-against-raw.
  - **Audit limitation:** the audit covers every *saved* scan. Device-side drops are bounded by the LiDAR timing rule, not counted directly.

## 5. Analyses (`evaluate.py`; one decision per complete mission; no packet or window splits)

**Primary model (learned)**
- Architecture: shared per-stop CSI encoder (1×1 subcarrier mixing, 2 temporal convolutions, mean/std pooling) + small map encoder + measured stop poses → fusion MLP → continuous route-frame (x, y). About 17k parameters.
- Training: AdamW (learning rate 1e-3, weight decay 1e-3), batch 16, up to 200 epochs, seed 0.
- Epoch selection: on an **inner validation split of the training data only**, then retrained on training + validation. Normalization uses training data only.

**The four analyses**

| # | analysis | test unit | inner validation |
|---|---|---|---|
| 1 | Repeatability | one block per room | the next block |
| 2 | **Primary: leave-one-position-out (LOPO)** | one mark per room (all its activities, routes, blocks, retries) | the next mark |
| 3 | Matched CSI swap | the 4 frozen pairs | the first non-pair mark |
| 4 | **Transfer** | R01 → R02 and R02 → R01, both run by the identical frozen pipeline before either is viewed | block 3 of the source room |

- **LOPO** also records whether each held-out mark lies inside the training marks' convex hull (diagnostic only).
- **Swap:** donors come only from the held-out pair, matched on activity, route, block and disturbance where possible (relaxations counted). The trained model and robot context are fixed. A move counts only if it is > 0.05 m closer to the donor's mark (jitter guard).
- **Transfer:** no target-room labels, statistics, empties or tuning.

**Controls**
- geometry + map only (CSI zeroed);
- CSI only;
- matched shuffled CSI (donors from training data at a different mark, same activity and route);
- training-position prior;
- route centre;
- **metadata-only leakage check** (ridge regression from block, activity, route, disturbance and plan order to position). It must not beat the prior;
- `no_tx` (with `main_tx`).

**Secondary:** straight vs L route, paired at equal listening time.

**Presence:** reported only with a valid checkpoint and a threshold fixed outside the test partition. **B3c has no saved weights, so presence is PENDING.** No silent retraining.

## 6. Decision rule
Frozen: see `DECISION_RULES.md`, implemented in `evaluate.decision`.

## 7. Power
Frozen assumptions: see `power_simulation.json` (`pilot.py power`).
- A true 0.30 m gain gives a POSITIVE verdict only **10–12%** of the time (about 90% INCONCLUSIVE).
- A ≥ 0.6 m gain gives POSITIVE **93–100%** of the time.
- With no signal, POSITIVE occurs **0%** of the time (INCONCLUSIVE 13–77%).

So this pilot can detect large effects only. **A null or inconclusive result does not show impossibility.**

## 8. Ethics and data
- Consenting adults only.
- **University clearance before recruitment.**
- Participant codes only. No names, audio or video in the data.
- Consent forms are stored offline, separately.

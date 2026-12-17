# E1-perp — complementary perpendicular left/right experiment (DESIGN ONLY; 14 Dec 2026)

Not part of E1. No GPU used. Needs separate approval and a separate budget.

## Why
E1's matched pairs are mirrored along the route (ahead / behind of the centre stop, same side of the route). The
complementary question is whether the person is on the **left or right of the robot's route**: mirrored across the
route line, pL = c + a·u + b·n and pR = c + a·u − b·n.

Geometrically, this is harder for a single receiver moving in a straight line. Mirroring across the route line is a
symmetry of the robot's own trajectory, so the only things that break it are the Tx position and the walls and
furniture. With a Tx on the route line itself, a perfectly symmetric room would make the two sides indistinguishable
from CSI. This experiment tests whether that symmetry-breaking is learnable.

## Feasibility (development rooms only; `feasibility.json`, `simulation/robot_testing/e1_perp_feasibility.py`)
Criterion: positions p and p' (mirror images across the route line) that are free, and hidden from every route point
(the same `body_hidden` test as E1), with |b| = 1–4 m and |a| ≤ 2 m.

| Source | Rooms | Feasible on the existing E1 route | Feasible on a fresh straight route | Either |
|---|---|---|---|---|
| S3DIS development | 24 | 6 | 9 | 11 |
| Procedural Proc_01–48 | 48 | 13 | 33 | 37 |

These are counts **before** the full-rate LiDAR audit, which rejected ≈ 9% of E1 missions (up to 50% in some rooms).

## Proposed design (to be frozen only after E1 Stage 1 is reviewed)
* **Rooms:** the ≈ 48 feasible development rooms (11 S3DIS + 37 procedural).
* **Pairs:** 2 perpendicular mirror pairs per room × 2 Tx (robot side, human side). A third Tx placed **on the route
  line** serves as the symmetric worst case.
* **Missions:** E1's sequential missions, settings and LiDAR audit unchanged; B and L motion, moving receiver.
* **Expected after audit:** ≈ 150–180 complete pairs in ≈ 45 clusters, a power similar to E1 (CI half-width ≈ 7–9
  points).
* **Model and controls:** identical to E1 (same encoder, GRU, heatmap). Target: the sign of the perpendicular
  coordinate in the route frame. Controls: map-only (not 50% by construction here, because the map differs between
  the two sides), shuffled CSI, shuffled pose, CSI-only.
* **Acceptance:** E1's §7 criteria with "perpendicular side" in place of "along-route side". The strongest control
  must include map-only, which can exploit room asymmetry.
* **Cost estimate** (measured 12.0 s per 10 s window): ≈ 48 rooms × 3 Tx × 4 missions × 3 windows ≈ 1,730 windows ≈
  **5.8 GPU h** rendering + ≈ 1.5 GPU h training.
  * A cheaper pilot, 2 Tx without the on-line Tx: ≈ 3.9 GPU h.

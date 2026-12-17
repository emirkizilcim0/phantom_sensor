# Non-collinear receiver route: future experiment (DESIGN ONLY, not rendered)

Prepared 14 Dec 2026 as part of E1.5 (Phase 5F). Nothing here has been rendered or trained. Running it needs your approval and a GPU budget.

## Why consider it

E1's three stops (s1, c, s3) lie on one straight line. Each leg has the room's own length d, 1.0–2.0 m (median 1.2 m), so the end stops are 2.0–4.0 m apart (corrected 14 Dec 2026; the first draft said 1.1 m).

**Geometric consequence**
- For receivers on a line, every person position and its mirror image across that line are the same distance from all three stops.
- Only the transmitter (Tx) breaks this left/right symmetry, and only through the Tx–person leg of the path.
- Along-route positions (E1's target) are not symmetric in this way. The stops sit at different x, so a collinear route does carry along-route information in principle.
- The collinear route mostly limits **perpendicular** (left/right) discrimination and full 2D localization. E1 measured those as secondary metrics: perpendicular error about 1.1 m, the same as map-only.

**Learning consequence**
- Seeing the scene from positions spread in two dimensions gives a learned model observations that differ in more than one direction.
- Multipath responses differ more between non-collinear viewpoints, so a learned model has more independent views of the same person.
- Whether this helps is an empirical question. Nothing in this design triangulates; the model is the same fully learned network family.

## Route shapes (same rooms, same person positions, paired with the straight route)

| shape | stops | legs | turn |
|---|---|---|---|
| straight (E1 reference) | s1 → c → s3, collinear | 2 × d | none |
| L | s1 → c → s3′, with s3′ at distance d from c, perpendicular to the first leg (left or right, chosen to keep the leg in free space) | 2 × d | 90° at c |
| triangle | s1 → s2 → s3 at the vertices of an equilateral triangle of side d | 2 × d | 120° at s2 |

**Held equal across shapes**
- Path length (2 legs of d) and travel speed (0.4 m/s plus 1 s per leg).
- Three listening windows of 10 s.
- Total mission time, within the 1 s turn overhead per leg.
- The optional 1.5 m approach, where the start is free.

The robot's heading changes at the turn. LiDAR scans and the online map follow the true pose, as in E1.

## Constraints (unchanged from E1)
- One robot, one physical receiver, one Tx at an assumed known position.
- No floor plan, no empty-room reference, no calibration.
- Causal online LiDAR maps: occupancy built only from scans up to the end of each stop.
- The person moves continuously (B and L modes, `micro_parts` replay). The person is never seen: a full-rate 5.5 Hz audit of **every** scan, requiring zero person returns, rejects the mission otherwise.
- **Network inputs:** CSI of each stop; stop poses (position **and heading**) in the robot's own frame at c; Tx position; elapsed time; online maps.
- **Kept out of the network:** stop geometry labels and candidate person locations.
- **Navigation:** every leg must be free in the LiDAR-visible map (E1's `line_free`, with margins), and a turn needs a 0.5 m clear radius.

## Targets and pairs
Positions mirror around c with the same person trajectory seed:
- **Along-route pairs:** ±x, as in E1.
- **Perpendicular pairs:** ±y, the `e1_perp` design. Feasible in 11/24 S3DIS and 37/48 procedural rooms on straight routes; L and triangle routes need a fresh feasibility pass.

**Primary endpoint:** 2D localization with the heatmap head.
- Median error and within 2 m.
- Gain over map-only and shuffled CSI, **paired by room and position** across route shapes, with cluster-bootstrap CIs.

**Secondary endpoints:** along-route and perpendicular pair accuracy; the pair-swap counterfactual.

## Size and cost (estimate)

Rendering cost is about 30 s per occupied mission at the locked Stage-1 settings (measured in E1) and about 0.3 s per empty mission.

| option | rooms | missions (occupied) | render GPU h |
|---|---|---|---|
| minimal | 37 procedural + 11 S3DIS with perpendicular feasibility; 1 Tx (robot side); B only; 4 positions; L + triangle | 48 × 4 × 2 = 384 | ≈ 3.3 |
| full | as minimal, with both Tx placements and both motions | 1,536 | ≈ 13 |

The straight-route reference is reused from E1 where the positions coincide. Perpendicular positions on straight routes need 48 × 2 = 96 more missions, about 0.8 h.

## When to run it (decision gate)

Render only if E1.5 shows **all** of the following:
1. A learned model can generalize a consistent spatial cue of person-signal size across unseen clusters, i.e. positive control P passes.
2. The real side signal survives impairment for familiar scenes (A4).
3. The remaining failure is explained by environment-specific multipath or by geometry, not by an implementation or optimization defect.

If P fails, fix the learning pipeline first. Non-collinear data would hit the same failure.

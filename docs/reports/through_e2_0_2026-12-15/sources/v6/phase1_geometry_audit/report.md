# v6 Phase 1 — radio geometry audit (13 Dec 2026)

**Verdict: CONFIRMED** under the rules in [rules.txt](rules.txt), which were written before any measurement. The current
simulator makes one physical wall act as two or more slab transmissions. It also uses up ray-interaction depth about
2.5× faster than Sionna's documented wall model. At room level this removes paths that reach the hidden person on
9 of 12 development links.

Scripts: `simulation/robot_testing/v6_geometry_audit.py` (`isolated`, `geometry`, `room`, `body`),
`v6_geometry_tests.py`, `v6_summarize.py`. Raw data: `isolated.json`, `crossings.json`, `room.jsonl`,
`summary_room.json`, `body.json`.
Invalid and quarantined: `room_smoke_INVALID_v6-centreline-1_wall_offset.jsonl`. It was rendered with the
misplaced corrected walls described in [INVALID_v6-centreline-1.txt](INVALID_v6-centreline-1.txt).

## 1.1 Implementation audit (Sionna RT 2.2.0)
* **Sionna's documented model.** `PathSolver` (path_solver.py:41–46) and `RadioMaterial`
  (radio_material.py:43–48) state that refraction and reflection coefficients model one slab of thickness `d`,
  including its internal reflections. They say walls "should be modeled as single flat surfaces". Every
  surface a ray crosses applies the full slab transmission matrix T(d).
* **Our implementation** (`s3dis_robot_mission.build_scene`, `raster_boxes`):
  * Every wall is a set of closed boxes from a greedy rectangle cover of the 0.1 m wall raster: 41–66 boxes per
    room, 0.1–0.4 m thick, with 42–68 pairs of boxes that share a face.
  * Every box gets the same material slab thickness, 0.1 m. The geometric box thickness plays no role (case C2
    below).
  * The floor, furniture (wood, 0.05 m), robot (metal) and person (wood, 0.08 m) are also closed boxes.
  * Box meshes split vertices per face (`write_box_obj` writes per-face normals). Sionna therefore treats box
    edges as free-floating edges, not wedges, and edge diffraction needs `edge_diffraction=True`. Diffraction was
    off in every historical render.
* **How a ray crossing a closed wall box is processed.** It is refracted at the entry face (T(0.1 m)) and again at
  the exit face (T(0.1 m)). That is two transmissions and two units of `max_depth`, without angular deflection.
  Face-sharing boxes add interactions: a 0.1 m wall split into two 0.05 m boxes gives three transmissions (case F).
* **Along random free-space segments in all 24 development rooms** (7,200 segments, 10,532 physical wall
  crossings), the current boxes produce **2.49 surface interactions per physical wall**. The corrected centre-line
  surfaces produce 0.91 (`phase2_simulator/tests.json`).

## 1.2 Isolated experiment
Setup: Tx and Rx only, plus the walls under test (40 m × 20 m, so nothing goes around them), 2.462 GHz, 200k rays.
Attenuation is relative to no wall.

| Material | Incidence | Plane (Sionna model) | Box 0.1 m (current) | Box 0.2 m | Two planes | Two boxes | One wall split into two boxes |
|---|---|---|---|---|---|---|---|
| plasterboard | 0° | 2.55 dB | 5.00 | 5.00 | 5.08 | 10.10 | 7.56 |
| plasterboard | 60° | 5.08 | 9.45 | 9.46 | 9.77 | 18.83 | 14.24 |
| brick | 0° | 3.31 | 6.45 | 6.46 | 6.60 | 13.06 | 9.78 |
| brick | 60° | 4.35 | 8.60 | 8.60 | 8.70 | 17.24 | 12.89 |
| concrete | 0° | 8.05 | 15.87 | 15.88 | 16.07 | 31.97 | 23.95 |
| concrete | 60° | 12.02 | 22.77 | 22.77 | 23.22 | 45.16 | 34.41 |

The 30° rows are in `isolated.json`. Transmissions on the direct path: plane 1, box 2, two boxes 4, split wall 3.
**Minimum `max_depth` for any path:** plane 1, box 2, two boxes 4.

* **One closed box behaves exactly like two separate walls** (C ≈ D): the slab is counted twice.
* **The extra loss is one full extra slab:** +2.45 / +3.14 / +7.82 dB at 0° for plasterboard / brick / concrete,
  and up to +10.8 dB per wall for concrete at 60°.
* **Numerically stable:** 200k → 1M rays and seed 1 → 2 change attenuation by ≤ 0.01 dB.
* **Delays:** the box path delay equals the plane's to within the box thickness. Rays are not deflected, so path
  length and phase differences come only from the slab matrix.

## 1.3 Room-level consequences
Setup: the 12 frozen development links and the original 10 s centre observation (five 2 s windows, packets
1200–2200). Carrier, breathing trajectory, partner position, Tx and Rx are all original.

The corrected geometry uses one centre-line surface per wall, with the same 0.1 m slab and the same material
(version `v6-centreline-2`). Only the wall geometry changes.

| | A boxes, depth 5 (current) | B boxes, depth 10 | **C centre-line, depth 5** | D centre-line, depth 8 | E centre-line, depth 10 |
|---|---|---|---|---|---|
| Weak links unobservable (window 0; rule_v2) | 6/6 | 2/6 | **2/6** | 1/6 | 0/6 |
| Strong links lost (window 0) | 2/6 | 0/6 | 0/6 | 0/6 | 0/6 |
| Weak unobservable in the majority of the 5 windows | 6/6 | 1/6 | 3/6 | 1/6 | 0/6 |
| Unobservable windows, all links | 37/60 | 9/60 | 11/60 | 3/60 | 1/60 |
| Exactly identical to empty (windows) | 5 | 0 | 3 | 0 | 0 |
| Links with any path touching the person | 5/12 | 12/12 | 11/12 | 12/12 | 12/12 |
| Median person power over 2% noise | −70.6 dB | +6.6 | +10.1 | +11.5 | +11.3 |
| Seed-stable (window 0) | 10/12 | – | 10/12 | – | 12/12 |
| Left/right difference > same-position seed variability (windows) | 31/60 | – | 52/60 | – | 52/60 |
| d′ > 1 after ESP32 impairments (windows) | 34/60 | 42/60 | 46/60 | 54/60 | 58/60 |
| Render time per link, median | 12.4 s | 11.6 s | **6.4 s** | 7.9 s | 7.7 s |

* **Rule test:** C changes the person effect by more than A's own ray-seed variability on **11/12 links** (≥ 3 of 5
  windows each). It changes the number of segments with a path touching the person on 9/12 links. The rule needs
  ≥ 4 of 12.
* **Reproduction:** A's window 0 reproduces the earlier v2 baseline. Every classification matches. The only
  numeric differences (up to 55% relative) are on three links whose effect is about 1e-6, below the 1e-5
  threshold: GPU floating-point noise.
* **Earlier depth results:** at depth 5 with boxes, two walls already use 4–6 of the 5 interactions, leaving none
  for a reflection off the person. The corrected geometry at the original depth 5 already reaches what boxes needed
  depth 10 for, and renders about 2× faster.

## 1.4 Verdict and caveats
**CONFIRMED.**
* The isolated condition holds for every material through the interaction clause (2 transmissions vs 1; the dB
  excess is ≥ 3 dB for brick and concrete).
* The room condition holds on 11/12 links.

The current geometry double-counts wall transmission, consumes depth about 2.5× too fast, and is the main reason
the weak links were unobservable.

Caveats, in the spirit of not over-claiming:
1. **The corrected model is not ground truth either.** Sionna's single-surface model has its own approximations:
   no ray deflection, and corner or face "glancing" contacts can't be represented (Phase 2, test T3).
   "Corrected" means consistent with the solver's documented assumptions, not validated against real
   measurements.
2. **The S3DIS wall raster may show both faces of a wall as two parallel lines** (seen in dev_00). Neither model
   can fix this. It would double-count walls in both.
3. **The person model is a second, independent problem (Phase 2.2).** The wood box is almost transparent and casts
   no shadow. Fixing the walls makes paths reach the person; it does not make the person a realistic scatterer.

# E1 — frozen design (13 Dec 2026), written BEFORE any E1 rendering or training

**Question.** Can a fully learned model, using only causally available robot observations, extract position
information about a never-seen hidden person from CSI collected at three sequential receiver stops? Measured on
held-out development room groups, and beyond what the online map, the robot/Tx geometry and shuffled CSI provide.

**Status:** frozen pending your approval of the multi-hour rendering. Changing anything below after rendering starts
requires a dated amendment in this file, with the reason, written before the results it affects are seen.

## 1. Simulator (approved by the user 13 Dec: centre-line walls, depth 10)
| Setting | Value | Evidence |
|---|---|---|
| Radio geometry | `v6-centreline-2`, depth 10, 2.462 GHz, specular + refraction, no diffuse, no diffraction | Phase 1–3 |
| Body | configuration **E**: the original wood box, provisional | G (tissue plates + diffraction) is **not** spatially converged at 1M rays (Phase 3.5); no G subset |
| Rays | **1M** (cost ≈ the same as 500k on this GPU; 500k → 1M drift was 4.8% / 8.2% median by seed) | `per_seed_convergence.json` |
| Ray seed | 1 for all renders | – |
| Render segment | **0.1 s** (10 packets) | `segtest/summary_segments.json`: 0.5 s has a 1.6× harmonic artefact at 2/4/6 Hz; 0.25 s leaves a 4 Hz excess on ≥ 10% of links; 0.1 s is within 0.05% mean / 1.6% max of a 0.05 s reference |
| Original-vs-corrected control | (A1: one sixth, stage 2) the matched moving B/L missions of one third of the room groups, rendered also with the original box walls at depth 5 (same rays and segments) | required control |

## 2. Missions (`slam_out/v6/e1/manifest.json`, produced by `simulation/robot_testing/e1_missions.py`)
* **Rooms:** the 24 development rooms of `slam_out/spatial/plan.json` (Area_1 / 2 / 4 / 5). The sealed confirmation
  buildings (Area_6, Proc_49–56) and `plan["test"]` are never read.
* **Each scenario is one sequential mission:**
  * a 1.5 m approach along the route;
  * listen 10 s at stop s1 → drive (distance / 0.4 m/s + 1 s) → listen 10 s at c → drive → listen 10 s at s3;
  * one continuous person trajectory for the whole mission;
  * **equal listening budget: 3 × 10 s.**
  * The stationary-receiver control is its own mission: the same approach, then 3 × 10 s at c.
* **Person:**
  * position: the plan's matched mirror pair (pL / pR) or one of two realistic hidden positions, with ±0.15 m jitter;
  * motion, from `micro_parts` of a per-scenario seed: S stationary, B breathing only, L breathing + shifts +
    occasional lean.
* **Never seen:** every 5.5 Hz LiDAR scan from the first approach pose to the end of the mission, with the person at
  that instant's position, must have zero person returns. Otherwise the jitter is redrawn (up to 30 times) or the
  scenario is rejected and listed.
* **Per room and transmitter (robot_side, human_side):**
  * matched pair × {S, B, L} moving (6);
  * matched pair × {B, L} stationary receiver (4);
  * 2 realistic × L moving (2);
  * 1 empty (static scene; noise drawn offline).

## 3. Inputs (strictly causal; nothing from the future, no empty reference, no floor plan)
Per stop k (k = 1..3, available only after stop k):
* **CSI:** 10 s ESP32-impaired amplitude [1000 × 52], using the measured impairment model `esp32_impair` with fresh
  draws in training and 8 fixed draws per scenario at test.
  * Per-window robust scaling only (divide by the window's median amplitude). **No time-mean removal.**
* **Robot pose:** at the stop, in the robot's own odometry frame (origin and heading = the first approach pose).
* **Transmitter position** in that frame (the documented known-Tx assumption).
* **Elapsed time** since the mission start.
* **Online map:** an occupancy grid from all LiDAR scans up to the end of stop k (0.15 m cells, 64 × 64, in the
  odometry frame).

Never inputs: true or candidate human coordinates, room or scenario identifiers, simulation seeds, labels, the
matched-pair structure.

## 4. Model (small, randomly initialised, no inherited weights, no detour or formula supervision)
* **Per-stop CSI encoder (shared across stops):**
  * a subcarrier convolution and a multi-scale temporal convolution over the 1000 packets (100 Hz, decimated to
    25 Hz inside the network);
  * attention pooling;
  * 64-d output.
* **Map encoder:** a small CNN over the 64 × 64 grid.
* **Accumulator:** a GRU over stops. Input per stop: [CSI embedding ‖ pose ‖ Tx ‖ elapsed time ‖ map embedding].
* **Heads:**
  1. **Spatial heatmap** over the 64 × 64 map cells. Per-cell logit from [map features at the cell ‖ GRU state ‖ the
     cell's coordinates]. These are the grid cells, not ground-truth candidates. Softmax over cells.
  2. **Left/right of the route** (the robot knows its own travel direction).
  3. **Presence.**
* **Training:**
  * cell cross-entropy on the true cell (occupied scenarios only);
  * BCE for side (occupied) and presence (all);
  * equal epochs for every model and control;
  * checkpoint chosen on an inner validation group only.
* **Parameter count:** about 150k. Every control uses the **same** network with the relevant input replaced, so
  capacity is identical.

## 5. Controls (each trained and tested like the main model)
| Control | Input change |
|---|---|
| Map-only | CSI replaced by zeros (map, poses, Tx kept) |
| Geometry-only | CSI and map removed (poses, Tx, time) |
| CSI-only | map, poses and Tx removed |
| Shuffled CSI | each scenario's CSI replaced by that of a random scenario from another room group (train and test) |
| Shuffled pose | poses and Tx permuted across scenarios (train and test) |
| Stationary receiver | the main model on the stationary-receiver missions (3 × 10 s at c) |

Pair-swap diagnostic (test only): pL's CSI with pR's map and context. A model that uses CSI must change its side
prediction.

## 6. Splits and statistics
* **Folds:** ~~leave-one-room-group-out over the 9 room-overlap groups~~ → superseded by amendment A1 (5 cluster
  folds over 56 clusters; S3DIS has 15 room-overlap groups, `fold_units(..., "group")`). Development windows that
  overlap by > 10% stay together.
* **Seeds:** 2 training seeds per fold; predictions averaged over seeds and the 8 test noise draws.
* **Secondary, area-held-out folds:** Area_1 / 2 / 4 / 5. Reported as "S3DIS area held out". These areas are **not
  verified to be different physical buildings** (S3DIS has 6 areas from fewer buildings), so no
  building-independence claim is made.
* **Paired comparison:** the difference in balanced left/right accuracy (model − control) per room group. The 95%
  interval comes from a cluster bootstrap over room groups (10,000 resamples).

## 7. Acceptance criteria (primary; frozen)
* **Primary set:** matched mirror pairs, motion B and L, moving receiver. At most 24 rooms × 2 Tx × 2 positions × 2
  motions = 192 missions (96 pairs).
  * **Only complete pairs count:** both pL and pR must be accepted by the LiDAR audit for the same room, Tx, motion and
    mode. A pair with one rejected side is excluded from the primary metric, but its accepted mission is still used
    for the secondary localization metrics.
  * The final count is in `manifest.json`, fixed before rendering.
* **PASS** requires all three:
  1. balanced left/right accuracy **≥ 60%**;
  2. **≥ 5 points** above the strongest of map-only and shuffled-CSI;
  3. the cluster-bootstrap **95% CI** of that improvement **> 0**.
* **INCONCLUSIVE:**
  * the point estimate meets (1) and (2) but the CI includes 0; or
  * the CI half-width exceeds 10 points, whatever the point estimate (a wide interval is inconclusive).
* **FAIL:** otherwise.
* **If PASS,** also required before any claim of "spatial information":
  * the improvement over shuffled-pose is > 0;
  * the pair-swap diagnostic flips the side prediction in more than half the pairs.

## 8. Reported separately (no pass/fail)
* median and P90 localization error (heatmap argmax, and expectation), within 1 m and within 2 m;
* correct room: the predicted cell lies in the same free-space region as the person, with regions from the raster
  with walls dilated 0.45 m so doors close;
* presence recall at a 5% false-alarm rate (negatives: 48 empty missions; resolution ≈ 2%, stated);
* false localization in empty rooms: the share of empty missions with presence above the 5%-FA threshold;
* everything by motion (S / B / L), by mode (moving / stationary receiver), by Tx side, by area;
* original-vs-corrected simulator: the same model trained and tested on the box-wall subset;
* actual mission duration including driving, next to listening time (30 s).

## 9. Amendment A1 (13 Dec 2026, before any E1 rendering or training)
**Reason.** A power simulation with the final S3DIS manifest (80 complete pairs, 13 groups) predicts a 95% CI
half-width of 10–14.5 points, so §7 would almost always return INCONCLUSIVE.

**Changes:**
* **Data.** Add one room per non-sealed procedural building, Proc_01–48 (`plan_proc.json`, `manifest_proc.json`):
  primary missions only (matched B/L, moving) + one empty mission per transmitter. That gives 172 more complete
  pairs. Each building is its own cluster.
* **Primary set.** All complete pairs from both sources: 252 pairs, 56 clusters (13 S3DIS room groups + 43
  buildings). Predicted CI half-width 6–8 points.
* **Folds.** 5 folds, each holding out whole clusters, stratified by source and by pair count. The dev_19 group (24
  pairs) is alone in its fold.
  * The bootstrap is over the 56 clusters.
  * Procedural buildings give a genuine "unseen building" test. S3DIS areas are reported only as "area held out".
* **Reported separately** (no pass/fail): S3DIS-only and procedural-only results, with their own clustered CIs.
* **Staging.**
  * **Stage 1:** primary missions and empties, all six controls trained → the §7 verdict.
  * **Stage 2,** only after you review stage 1: S3DIS stationary-receiver missions, stationary-person missions,
    realistic positions, and the original-vs-corrected (box-wall) control on one sixth of the primary missions.
  * The §7 shuffled-pose and pair-swap requirements for claiming "spatial information" use stage-1 data only.

Expected before running: stationary (S) people should be near chance (no reference-free signal; Phase 3). If S
scores well, that indicates a shortcut and will be investigated.

## 10. Amendment A2 (14 Dec 2026, before any E1 rendering or training; your approval of A1 + Stage 1 with conditions)
1. **Primary target renamed: along-route localization.**
   * Every matched pair is mirrored *along* the robot's travel direction:
     pL = c + a·u + b·n and pR = c − a·u + b·n, with u the route direction and n the perpendicular.
   * Verified: all 252 complete pairs differ in the sign of the along-route coordinate; 0 differ in the sign of the
     perpendicular coordinate.
   * The binary target is therefore **"is the hidden person ahead of or behind the route's centre stop c, along the
     travel direction"** (a = ±0.8–2.0 m), with the person on the same side of the route in both cases.
   * It is **not** a left/right-of-the-route test.
   * Everywhere above, "balanced left/right accuracy" means **balanced along-route side accuracy**.
   * A complementary perpendicular experiment is designed separately (`slam_out/v6/e1_perp/design.md`). It is not
     part of E1.
2. **Folds frozen** in `folds.json` (`e1_folds.py`): all 63 clusters, including the 7 without complete pairs.
   * 15 S3DIS room-overlap groups + 48 procedural buildings; 5 folds of 8–16 clusters, 48–52 pairs each.
   * The dev_19 group shares fold 0 with 7 procedural buildings.
   * For test fold k: validation = fold (k+1) mod 5; training = the other three.
3. **Shuffled-CSI and shuffled-pose controls** draw only from **another cluster of the same partition** (train ↔
   train, validation ↔ validation, test ↔ test), with occupancy matched: occupied ↔ occupied, empty ↔ empty.
   * Shuffled CSI destroys spatial information while keeping presence statistics.
   * Every partition has ≥ 2 clusters (asserted). No observation crosses partitions.
4. **Rendering locked** (`e1_render.py`, `stage1_lock.json`):
   * fixed settings: E, centre-line, depth 10, 1M rays, 0.1 s segments, ray seed 1;
   * Stage-1 missions only: 684 = 224 S3DIS + 460 procedural; 1,620 occupied windows;
   * manifest, fold and plan SHA-256 frozen; `--verify` checks every file's metadata.
5. **Power** (`power.json`, `e1_power.py`): P(CI > 0) and P(all criteria pass) are reported separately.
   * Example: true 60% → P(CI > 0) 0.55–0.88 but P(PASS) 0.40–0.57.
   * True 65% → P(PASS) 0.87–0.99.
6. **Localization (heatmap head kept).** For the main model and for its improvement over map-only and over shuffled
   CSI, each with a cluster-bootstrap 95% CI, report:
   * median and P90 localization error;
   * within 1 m and within 2 m;
   * along-route and perpendicular coordinate error (in the route frame);
   * presence recall at matched false alarms (5% of empty missions).

   Each is reported **separately for S3DIS and procedural**, and pooled.
   * Passing the binary along-route test **is not** evidence of two-dimensional localization. That needs the
     heatmap metrics to beat both controls.
   * Localization metrics use all Stage-1 occupied missions, including those in incomplete pairs.
7. **Approach leg:** **200 of the 252 complete pairs have no initial approach.** The 1.5 m approach start along −u was
   not free or reachable (route clearance), so those missions start listening at s1. Their LiDAR audit starts at the
   s1 pose. The robot's prior history before s1 is not simulated, so the "never seen" guarantee covers the mission
   itself, not earlier exploration. Results are reported by with / without approach.
8. **Training budget** within the approved ≈ 7.7 GPU h: rendering capped at 5.9 h (`--budget-h`), training ≤ 1.8 h.
   If training would exceed this, the second training seed is dropped for the controls first (stated in the report).
9. **Training-time ESP32 impairment.** Draws are precomputed once on the CPU (16 training + 8 test draws per mission)
   and then decimated to 25 Hz by 4-packet averaging. This is the same fixed pooling the network would apply as its
   first layer, done once for speed. It decides nothing.

## 11. Amendment A3 (14 Dec 2026, ≈ 13:30, before any E1 training or evaluation; no E1 result inspected)
Corrections from your independent reviewer.
1. **Heatmap resolution: the frozen 0.15 m is restored.**
   * The implementation had silently used 0.2 m cells. The only possible reason was target coverage, and it doesn't
     apply: all 540 Stage-1 targets lie inside both grids (|along| ≤ 1.99 m, |perpendicular| ≤ 3.98 m; the 0.15 m grid
     covers ±4.8 m).
   * Grid geometry is defined once in `e1_data.py` (`GRID = 64`, `CELL = 0.15`, `to_cell`, `cell_centres`) and
     imported by training and evaluation. A test confirms that every point maps to a cell whose centre is within
     CELL/2 on each axis.
   * The 0.15 m maps are stored in `maps_cell150mm.npz`; the 0.2 m `maps.npz` is kept unchanged and unused.
2. **Presence.**
   * Each fold's threshold is frozen on that fold model's **validation** empties (95th percentile of seed-averaged
     validation scores), then applied unchanged to its test missions. Reported: test recall and the **actual** test
     false-alarm rate, plus the recall gain over map-only and shuffled CSI (cluster CI).
   * About 29 validation empties per fold, so a 95th percentile rests on the top one or two scores; this is stated
     with the result.
   * The test-percentile threshold is kept only as a descriptive ROC operating point.
   * Validation predictions are saved by training.
3. **Verdict logic** (`e1_eval.verdict`):
   * any CI half-width > 0.10 → INCONCLUSIVE, whatever the point estimate;
   * otherwise PASS / INCONCLUSIVE (CI includes 0) / FAIL exactly as §7.
   * Regression tests (`e1_eval_tests.py`) cover 8 unit cases, including boundaries, and integration PASS, FAIL and
     wide-CI INCONCLUSIVE runs. All pass.
4. **Counterfactual pair-swap restored** (main model; map-only as a sanity control).
   * For every complete test pair (A, B), A's CSI is fed with B's context (stops, Tx, time, map) and vice versa,
     averaged over the 8 test draws and seeds.
   * Reported separately:
     * the prediction change |p(CSI_A, ctx_B) − p(CSI_B, ctx_B)|;
     * the classification flip rate (the side decision changes);
     * how often the swapped prediction follows the swapped-in CSI's own decision.
   * Pair-ordering accuracy is kept as an additional metric.
   * The §7 spatial-claim check uses flip rate > 0.5.
   * Within these along-route pairs the two contexts are almost identical (same room, Tx, route and map), so the swap
     mainly tests whether the side decision follows the CSI.
5. **Shuffled pose** now uses occupancy-matched donors from another cluster of the same partition, as A2 states. Only
   shuffled CSI did this before. A donor audit on the real metadata, both modes, all folds and partitions, finds 0
   violations, and every prediction file stores its donors.
6. **Coverage check.** Evaluation aborts unless every Stage-1 mission has a prediction from every variant.

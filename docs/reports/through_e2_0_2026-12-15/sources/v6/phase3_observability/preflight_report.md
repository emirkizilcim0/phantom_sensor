# v6 Phase 3.5 — preflight validation (13 Dec 2026)

**Approved by you:** centre-line walls and depth 10.
**Preflight GPU used:** ≈ 11.6 of the 20 extra minutes:
* E convergence re-render, 2.4 min;
* segment test, 2.1 min;
* runtime measurement, 7.1 min.

Total for v6: ≈ 60 of the 75 approved minutes. No E1 rendering, training or installation was started.

## 1. Convergence cache collision: fixed and verified
* **Confirmed:** `convergence()` saved `conv_{link}_{rays}_{seed}.npz`, so configuration G overwrote E.
  * All 72 files in `cfr/` are G's. Recomputing the statistics from them reproduces G's JSON exactly (max relative
    difference 0.0 over 144 windows) and does not reproduce E's.
  * The files are kept unchanged; `cfr/README.txt` documents this.
* **New cache keys** (`cache_path`) contain the kind, configuration id, geometry version, rays, ray seed, segment
  length and link: for example `conv_E_v6-centreline-2_r1000000_s101_seg50_link07.npz` in `cfr_v2/`. The E1
  renderer uses the same fields plus room, transmitter and scenario.
* **E's JSON is independently verified.** A full re-render of E's 72 convergence records under the new keys
  reproduces the original JSON: person-effect relative difference median 1.2e-7, max 1.2e-5 (GPU rounding), and 0
  presence-class differences.

## 2. Convergence rechecked per seed (`per_seed_convergence.json`)
| | E seed 1 | E seed 101 | G seed 1 | G seed 101 |
|---|---|---|---|---|
| Presence-class changes, 500k → 1M | 0 | 1 | 0 | 0 |
| Person-effect drift 500k → 1M, median / P90 | 4.8% / 19% | 8.2% / 23% | 20% / 36% | 13% / 29% |
| Person-effect drift 200k → 1M, median / P90 | 15% / 39% | 15% / 53% | 39% / 67% | 36% / 59% |
| Left−right CFR difference drift 500k → 1M, median / P90 | 16% / 41% | 19% / 56% | 45% / 92% | 49% / 138% |
| Left/right shape-signature correlation 500k vs 1M, median (10th percentile) | 0.98 (0.86) | 0.99 (0.90) | 0.91 (−0.26) | 0.81 (−0.91) |

At 1M rays, comparing ray seed 1 with seed 101:

| | E | G |
|---|---|---|
| Ray-seed noise / left−right CFR difference, median (P90) | 0.17 (0.34) | 0.57 (1.09) |
| Ray-seed noise / left−right shape signature, median (P90) | 0.28 (0.59) | **1.00 (2.16)** |
| Windows where the spatial signal exceeds the seed noise | 22/24 | 12/24 (shape) |

* **Your reviewer's numbers are reproduced** (4.8% and 8.2%).
* **E is spatially stable at ≥ 500k.** The direction of the left/right signature is preserved (correlation
  0.98–0.99), and seed noise is well below the spatial difference.
* **G is not spatially converged at 1M.** Its reference-free left/right signature changes as much under a ray-seed
  change as between left and right, and sometimes flips sign between 500k and 1M.
* **G is therefore not used in E1.** Making G usable would need its own ≥ 2M-ray convergence study (diffraction paths
  are found stochastically). That is not proposed now.
* **E1 uses 1M rays.** It costs only ≈ 10% more than 500k at the E1 settings (§5) and removes the 5–8% residual drift.

## 3. Segment duration (`segtest/summary_segments.json`)
Setup: E at 500k, 12 links, a 4 s window. Reference: 0.05 s segments on 4 links, 0.1 s on the other 8.

| Segments | Harmonic power at 1/Δ, 2/Δ, 3/Δ vs reference, median / P90 | Excess over breathing-band power, median / P90 | Deviation from reference, mean / max (median) |
|---|---|---|---|
| 0.5 s | 1.62× / 2.15× (2, 4, 6 Hz) | 1.8% / 8.3% | 2.6% / 16% |
| 0.25 s | 0.97× / **1.87× (4, 8, 12 Hz)** | 0.0% / 0.4% | 1.1% / 7.2% (P90 max 23%) |
| **0.1 s** | 0.67× / 1.5× (10, 20 Hz) | 0.0% / 0.05% | **0.05% / 1.6%** |

* **0.25 s removes the artefact in the median, but it moves to 4 Hz on ≥ 10% of links.** Those links also deviate
  from the reference by up to 23%.
* **0.1 s agrees with the 0.05 s reference within 0.05% (mean)**, with no artefact in the band a temporal model would
  use.
* **Chosen: 0.1 s.** It is the only setting that is numerically converged; its cost is in §5.
* Raw boundary-to-within-segment step ratios are still 15–20× at 0.25 and 0.1 s. The path set still updates only at
  boundaries. What makes 0.1 s acceptable is that the absolute jumps are small: 0.05% mean deviation, and spectral
  excess ≤ 0.05% of the breathing band.

## 4. Three-stop design corrected (`simulation/robot_testing/e1_missions.py`, `slam_out/v6/e1/manifest.json`)
* **The old diagnostic was wrong for E1.** `multistop()` used packet 1200 at every stop. It stays a within-scene
  diagnostic only.
* **Each E1 scenario is a physically sequential mission:**
  * a 1.5 m approach;
  * 10 s at s1, drive (distance / 0.4 m/s + 1 s), 10 s at c, drive, 10 s at s3;
  * one continuous person trajectory (stationary, breathing only, or breathing + shifts + leans);
  * equal listening (3 × 10 s) for the moving receiver and the stationary-receiver control (3 × 10 s at c).
* **Full-rate LiDAR audit:** every 5.5 Hz scan from the first approach pose to the end, with the person at that
  instant's position. A scenario is accepted only with zero person returns; otherwise it is redrawn or rejected and
  listed.
* Counts: §5.

## 5. Exact manifest, power and budget
**S3DIS development rooms** (`e1/manifest.json`):
* 24 rooms, 15 room-overlap groups;
* 567 missions accepted, 57 rejected by the LiDAR audit (rooms dev_07, dev_12, dev_18 and dev_23 account for 48);
* 110,915 scans audited.

| Mission type | Count | 10 s windows |
|---|---|---|
| Matched, stationary person (S), moving receiver | 87 | 261 |
| Matched, breathing (B), moving | 88 | 264 |
| Matched, leaning (L), moving | 88 | 264 |
| Matched B, stationary receiver | 87 | 261 |
| Matched L, stationary receiver | 88 | 264 |
| Realistic hidden position, L, moving | 81 | 243 |
| Empty (one static render per window) | 48 | 144 |

Complete primary pairs (B/L, moving): **80, in 20 rooms and 13 groups**.

**Power problem found.** A simulation of the cluster-bootstrap interval with these exact pair counts per group gives a
95% CI half-width of **10–14.5 points for any true effect**. That breaks the "wide interval = inconclusive" rule
almost always: a true 65% against 50% would clear zero only ≈ 50% of the time. Rendering this design alone would
predictably end INCONCLUSIVE.

**Fix: procedural extension** (`e1/plan_proc.json`, `e1/manifest_proc.json`):
* one room per **non-sealed** procedural building, Proc_01–48 (Proc_49–56, Area_6 and Area_3 untouched);
* planned with the same `plan_room`;
* primary missions only (matched B/L, moving) + one empty mission per transmitter;
* 460 missions accepted, 20 rejected, 79,240 scans audited;
* **172 complete pairs in 43 independent buildings**.

**Combined:** 252 pairs in 56 clusters → expected CI half-width **6–8 points**. P(CI > 0) is 0.94–1.00 if the true
accuracy is 65%, and 0.61–0.93 at 60%. Procedural layouts are synthetic, so results are also reported separately by
source (S3DIS / procedural).

**Measured runtime** at the E1 settings (E, 1M rays, 0.1 s segments; real sequential missions from dev_00):
**12.0 s per 10 s window** (500k rays: 10.9 s). Empty missions need one render per window.

| Stage | Content | Occupied windows | GPU |
|---|---|---|---|
| **1 — primary verdict** | S3DIS B/L moving (176 missions) + procedural B/L moving (364) + all 144 empties | 1,620 | **≈ 5.4 h rendering** + ≈ 0.3 h empties and scene builds |
| 1 — training | main model + 5 controls × 5 cluster folds × 2 seeds = 60 small runs | – | ≈ 2 h (**estimate, not measured**) |
| 2 — explanation (after reviewing stage 1) | S3DIS stationary receiver (175), stationary person S (87), realistic positions (81) | 1,029 | ≈ 3.4 h |
| 2 — original vs corrected | box walls, depth 5, on one sixth of the primary missions (≈ 90) | ≈ 270 | ≈ 1.4 h (box cost estimated at 1.6× E, from the Phase 3 timings) |

Totals: **stage 1 ≈ 7.7 GPU h; everything ≈ 12.5 GPU h.** Recommended: approve stage 1 only. The stage-1 verdict
uses only map-only and shuffled-CSI as comparators, which stage 1 contains.

## 6. E1 design
Frozen in [`../e1/E1_design_frozen.md`](../e1/E1_design_frozen.md):
* simulator E, 1M rays, 0.1 s segments;
* strictly causal inputs;
* a small shared encoder + GRU with a spatial heatmap, side and presence heads;
* the six controls at equal capacity;
* leave-one-room-group-out folds with a cluster bootstrap;
* PASS / INCONCLUSIVE / FAIL defined before rendering.

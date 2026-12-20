# Transfer 23 • Movement-aware Wi-Fi fusion and robust hidden-person localization

**Decision.** Primary acceptance failed. The movement–Wi-Fi claim was inconclusive with a negligible effect. T19
remains the comparator. Nothing was installed and the Pygame defaults are unchanged. 136 of 180 GPU minutes were
used, all for CUDA rendering.

![Differences from T19](primary_forest.png)

## What was tested
* **New data.** 152 new procedural buildings with 8 hidden walkers each, and corrected last-packet timing. Every walk
  was replayed on a moving 1 m + 1 m L route and on an equal-time stationary route, with paired noise.
* **New model.**
  * A raw-amplitude listen encoder with early geometry conditioning.
  * Causal accumulation across the three stops.
  * Per-cell Wi-Fi conditioning on top of the frozen T19 spatial stack.
  * Reliability, switch and all-miss heads.
  * A map-only twin of the same capacity.
* **Locking.** Selection used validation only. Rules, weights and thresholds were locked before the 48 ordinary and
  24 matched-distance test buildings were generated.

## Results (ordinary test, moving route, LiDAR scan at each stop)

| | T19 | T23 | Change, 95% interval |
|---|---:|---:|---:|
| P90 | 8.04 m | 8.05 m | +0.01 m [−0.17, +0.10] (needed ≤ −0.30) |
| Over 6 m | 25.5% | 25.0% | −0.5 pt [−4.2, +2.6] (needed ≤ −3) |
| First within 2 m | 38.3% | 39.6% | +1.3 pt [−1.3, +4.2] |
| Any of three within 2 m | 70.8% | 70.8% | 0 |
| Median | 3.12 m | 3.05 m | −0.06 m [−0.81, +0.34] |

On matched-distance buildings, reordering made the deployment setting worse:
* P90 +0.31 m [0, +0.62];
* over 6 m +5.2 pt [0, +12.0].

Confidence AUROC fell from 0.70 on ordinary walks to 0.59–0.65 on matched walks.

## Wi-Fi and movement

![Wi-Fi controls](test_controls.png)

* **Wi-Fi contributes.** Removing it before the frozen stack drops the heatmap mass within 2 m of the person from
  0.220 to 0.141. The map-only twin loses 8.6 points of first hits.
* **Movement does not detectably add Wi-Fi evidence.**
  * Moving vs stationary: +0.0006 [−0.004, +0.005].
  * The early listens help nearly as much when the robot never moved: +0.016 vs +0.011.
  * The planted controls show the model can learn a movement-comparison cue (98% vs 91% side accuracy) and a
    geometry-conditioned cue when the channel contains one.

## Where the large errors come from
* **Infeasible regions.** About half of T19's first regions on ordinary buildings sit in non-standable or
  disconnected cells. These cover 72 of its 98 misses over 6 m.
* **Upper bound on fixing this.** A privileged diagnostic that promotes the first feasible of T19's three regions
  would cut P90 by 0.32 m and misses over 6 m by 5.2 points.
* **Next step.** A learned feasibility re-ranker is the smallest promising step.
* **Other categories.** Misranking and the map prior dominate the matched set. Stale observations and misleading
  Wi-Fi are rare.

## Implementation audit
* **T20 stationary route.** The earlier allegation that it was not stationary was refuted by a fresh CUDA re-render.
* **Label lead.** Labels in T12–T21 data lead the rendered body by a median of 0.33 m. The frozen stack was trained
  with that lag.
* **50-packet segments.** They remain only weakly detectable (58% for a coarse-vs-fine discriminator).
* **New finding.** CUDA and LLVM (CPU) Sionna renders of the same jobs differ by up to 42%, so all T23 renders use
  CUDA.

The full report, the answers to the ten questions, the audits, the frozen rules, the GPU ledger and the reproduction
steps are in `slam_out/v6_next/transfer_23` (start with `FINAL_REPORT.md`). Code:
* `simulation/v6next/t23_*.py`
* `models/movement_fusion.py`

Traces are under `D:\kiroshi_cache\v6_next\transfer_23`. This is simulation only: one walker, one Tx, one receiver,
and a simplified body.

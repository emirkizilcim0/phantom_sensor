# Transfer 27 — Choosing a first sector and point

19 December 2026 · Simulation only · Single hidden walker

**Decision — retain Transfer 26 in the simulator.** Neither T27 model passed the [predeclared criteria](../../../slam_out/v6_next/transfer_27/PLAN.md). Both orderings preserve the combined sectors and all three search centers. [Pygame instructions and validation screenshot](PYGAME.md)

## First sector

Each outcome asks whether the walker is inside the sector recommended first, including walks that miss both sectors. The comparator searches the T26 sector containing the original first center. Test buildings are new to all versions. Comparisons below use the same inputs for each method.

| Choice | Ordinary, 36 buildings | Matched, 18 buildings |
|---|---:|---:|
| T26 first |132/288 · 45.8%|63/144 · 43.8%|
| T27 first |141/288 · 49.0%|68/144 · 47.2%|
| Larger sector first |137/288 · 47.6%|70/144 · 48.6%|
| Higher predicted mass first |140/288 · 48.6%|68/144 · 47.2%|
| T27 with swapped Wi-Fi |43.1%|51.4%|
| Either sector, unchanged |199/288 · 69.1%|96/144 · 66.7%|
| Mean area searched first, T26 → T27 |19.79 → 21.74 m²|21.97 → 23.12 m²|

T27 gained 3.13 percentage points [−1.04, +7.99] on ordinary walks and 3.47 [−0.69, +9.03] on matched walks. Both intervals include zero. The first search covered more area on average. T27 beat larger-first by 1.39 points [−0.35, +3.47] on ordinary walks and trailed by 1.39 [−5.56, +2.78] on matched walks. Estimates use 5,000 paired bootstrap draws of whole buildings with marginal 95% intervals.

T27 switched sectors 42 times on ordinary walks, gaining 18 hits and losing nine. Five buildings improved, one worsened and 30 tied. All nine net hits came from the 12.5 m group. In the matched set T27 switched 19 times, gaining eight hits and losing three. Correct Wi-Fi beat swapped sequences by 5.90 points [1.39, 10.77] on ordinary walks, with no clear gain on matched walks. Swaps change the upstream search as well as the priority decisions.

## First location estimate

| Metric | Ordinary T26 | Ordinary T27 | Matched T26 | Matched T27 |
|---|---:|---:|---:|---:|
| Within 1 m |10.8%|10.8%|11.1%|10.4%|
| Within 2 m |94/288|96/288|38/144|36/144|
| Median error |3.63 m|3.28 m|5.32 m|5.40 m|
| P90 error |8.03 m|7.87 m|8.65 m|8.66 m|
| Errors over 6 m |79|74|65|65|
| Valid first center |70.1%|65.6%|74.3%|75.7%|
| Any of three within 2 m |60.8%|60.8%|48.6%|48.6%|

The ordinary large-error rate changed by −1.74 points [−4.51, +0.35]. T27 prevented seven large misses and introduced two. Its first choice less often had 30 cm clearance inside the simulated window. On matched walks it prevented seven large misses and introduced seven. T27 chose the first point outside its preferred sector in 23 ordinary and 16 matched cases. These disagreements matter for a robot following the recommendation.

## Training, checks and limits

* Used the prior 64 T23 training buildings and 16 validation buildings. For every training example, a T26 polar model fitted on the other three groups of buildings produced the sector pair. Earlier frozen components retain their original training lineage. The ensemble predicts first-sector membership including a neither class. A separate dense risk model uses learned posterior features and earlier spatial outputs to rank the fixed three centers. The original joint center head reduced validation hits, so the [validation amendment](../../../slam_out/v6_next/transfer_27/PROTOCOL.md) records its replacement before held-out scoring.
* The 54 test buildings come from new procedural seeds and occupancy hashes with 12, 12.5 and 13 m windows. The single receiver listened at three stops on a right-angle route. Each of the eight hidden walks per building used corrected radio timing. In each matched pair, bearings differ by at least 90° and Tx and Rx distance gaps are each at most 0.5 m over the final half second. All walks passed the visibility and collision checks.
* The [independent audit](audit.py) checked the locked files, fresh manifests, final packet and target alignment, and replayed T26 on the saved traces. It verified the same two sectors and the same three centers on every walk, and reproduced the continuous containment and point metrics. All outcomes assume a walking person present. They do not measure detection, real hardware or interactive navigation.
* The most useful follow-up would train a single decision for the sector and a feasible center within it. Evaluate at equal first-search area and retain both original sectors when confidence is low. The 39 disagreements provide a diagnostic, not a new training set.

## Files and reproduction

[Study outputs](../../../slam_out/v6_next/transfer_27/) · [Ordinary report](../../../slam_out/v6_next/transfer_27/test_report.json) · [Matched report](../../../slam_out/v6_next/transfer_27/matched_report.json) · [Replay checks](../../../slam_out/v6_next/transfer_27/checks.json) · [Sector network](../../../models/sector_priority.py) · [Risk model](../../../simulation/v6next/t27_refine.py)

In a fresh workspace with the earlier caches and weights, run t27_data.py separately from the training sequence in simulation/v6next. The training order is t27_oof.py, t27_fit.py, t27_refine.py, then t27_eval.py with lock, test and matched as separate arguments. The generated radio traces are under D:/kiroshi_cache/v6_next/transfer_27. Existing outputs have overwrite guards. Rerun the independent check from the project root with `python -B docs/reports/transfer_27_2026-12-19/audit.py`.

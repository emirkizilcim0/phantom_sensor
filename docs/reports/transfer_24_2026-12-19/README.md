# Transfer 24 — Choosing the first search region
19 December 2026 · Simulation · Single hidden walker

**Primary test passed. Hold deployment.** In 48 new ordinary buildings, reordering the existing three regions prevented 23 large misses and introduced four. In 24 new distance-matched buildings the net improvement was four misses, but P90 rose by 0.053 m. The [pre-test plan](../../../slam_out/v6_next/transfer_24/PLAN.md) calls for withholding deployment on a matched regression. No change to Pygame, presence detection or funnel width.

![First-choice error distributions for both tests](error_curves.png)

## Experiment

* Trained three neural networks with shared convolutional layers and two outputs per grid cell. One predicts whether the cell lies in the simulated window. The other predicts whether it has over 30 cm clearance inside the window. Labels use simulator truth only for supervision and scoring. At inference the networks use three aligned partial scans and local coordinates, without an empty reference, prior map, true window size or connectivity veto.
* Used 64 T23 training buildings, their original views plus 1,280 additional three-stop views with varied offsets and 8–12 m windows. Selected checkpoints and ranking settings on 16 T23 validation buildings. A separate neural control learned from radial distance alone.
* Validation selected the boundary head alone for reordering. If its probability for the first center is below 0.60, compare the three using the learned boundary scores and T19 coverage and risk outputs. The scoring weights are fixed by validation. The clearance head contributed to the alternative replacement policy. That policy reduced ordinary P90 to 6.99 m but lowered first hits to 39.8% and matched any-three to 65.1%. No post-test switching.
* The [lock](../../../slam_out/v6_next/transfer_24/lock.json) covers the weights, choice, plan and key dependencies. Test and matched buildings use disjoint seeds and occupancy hashes checked against prior manifests. They share the procedural generator. Each size has 16 ordinary and eight matched buildings. Every building has eight walks with a fixed transmitter and a single receiver at three stops separated by two perpendicular 1 m moves. The corrected radio schedule uses 400 packets per stop. The geometry audit found zero visible walks and zero intersections under the simulated body checks.
* Matched walks form four pairs per building with directions at least 90° apart, Tx and Rx distance gaps each at most 0.5 m for the last 0.5 s. Earlier observations may still differ in distance. Each example assumes a walker is present. These results do not measure detection, breathing, stationary people or real hardware.

## Held-out performance

Distances are from the first center to the final position. A hit requires error strictly below the stated threshold. Validity requires the clearance label.

| Metric | Ordinary T19 | Ordinary T24 | Matched T19 | Matched T24 |
|---|---:|---:|---:|---:|
| Walks |384|384|192|192|
| Median error (m) |2.82|2.38|4.83|4.54|
| P90 error (m) |7.61|7.16|7.97|8.02|
| Over 6 m |90|71|71|67|
| Within 1 m |16.4%|17.2%|12.0%|14.1%|
| Within 2 m |40.6%|43.5%|30.7%|33.9%|
| Within 3 m |52.1%|57.0%|39.1%|42.2%|
| First center outside window |45|13|29|15|
| First center valid |63.3%|69.3%|64.1%|72.9%|
| Any of three within 2 m |72.4%|72.4%|65.6%|65.6%|
| Any valid hit within 2 m |59.9%|59.9%|51.0%|51.0%|
| Valid centers across all three |63.8%|63.8%|64.9%|64.9%|

Paired differences use 5,000 bootstrap resamples of whole buildings. Intervals are marginal 95% intervals. Primary targets were a reduction of at least 0.30 m P90 and 3 percentage points over 6 m, both intervals below zero, with no observed losses on protected metrics. The primary intervals narrowly exclude zero. They do not establish the minimum effect sizes with 95% confidence.

| T24 minus T19 | Ordinary difference [95% interval] | Matched difference [95% interval] |
|---|---:|---:|
| P90 (m) |−0.446 [−1.068, −0.042]|+0.053 [0.000, +0.498]|
| Over 6 m (points) |−4.95 [−10.68, −0.26]|−2.08 [−5.21, +0.52]|
| Median (m) |−0.440 [−1.086, +0.007]|−0.289 [−1.526, +0.292]|
| Within 2 m (points) |+2.86 [−0.26, +6.25]|+3.12 [−1.56, +8.33]|

### Size dependence

| Window | Ordinary over 6 m, T19 → T24 | Ordinary P90 (m) | Matched over 6 m, T19 → T24 | Matched P90 (m) |
|---|---:|---:|---:|---:|
|8.5 m|19.5 → 13.3%|6.88 → 6.32|18.8 → 17.2%|6.66 → 6.49|
|10 m|27.3 → 19.5%|7.88 → 7.30|42.2 → 39.1%|7.95 → 8.21|
|11.5 m|23.4 → 22.7%|7.74 → 7.74|50.0 → 48.4%|8.50 → 8.50|

The ordinary benefit concentrates in smaller windows. The model may learn how synthetic windows are cropped. Generalization to full buildings with no artificial cutoffs remains open.

### What did the sensors contribute?

Boundary and clearance AUROC on the ordinary grid were 0.942 and 0.914 versus 0.773 and 0.720 for distance alone. On matched buildings these were 0.929 and 0.906 versus 0.815 and 0.760. Reordering changed 57 ordinary and 21 matched first choices. The set of centers was identical on every walk.

The Wi-Fi control swaps entire observation sequences within the same building, using the paired partner on matched walks. On ordinary walks, first hits fell from 43.5% to 29.4% with swapped radio, a 14.1 point advantage [8.6, 19.8] for correct input. The map baseline reached 30.2%. On matched walks the advantage over swaps was 3.1 points [−4.7, 12.0] and the map baseline reached 31.8%. This supports a contribution from the existing Wi-Fi pipeline on ordinary walks. The T24 improvement over T19 comes from scan-based ranking. Directional discrimination at similar ranges remains unresolved.

### Remaining failures and next experiment

Of 71 ordinary large misses, 10 fell outside, 23 lacked clearance inside and 38 were clear but far away. Of 67 matched large misses, 54 were clear but far away. Another candidate was within 2 m in 20 ordinary and 24 matched misses. All three exceeded 6 m in 16 and 10 cases respectively. A useful next test would train on matched alternatives with similar ranges and learn to defer ambiguous first choices. Compare at equal decision coverage, protect all three candidates and test on fresh buildings with wider or uncropped maps.

## Reproduction and recovery

[Saved artifacts](../../../slam_out/v6_next/transfer_24/) include weights.pt, choice.json, trials.json, both manifests, audits, predictions, full reports and two independent readbacks. Caches use D:/kiroshi_cache/v6_next/transfer_24. Parallel rendering hit CUDA errors and parallel planning exhausted memory. A Windows subprocess wrote scratch maps into the T23 directory. Those new files were isolated in unused_planning_attempt. The sequential runner reused verified completed renders, generated the matched manifest in T24 and verified all 72 traces. No scoring settings changed.

From the project root, rerun the read-only prediction checks and regenerate the diagnostic files with the following commands.

```powershell
python -B simulation/v6next/t24_review.py
python -B simulation/v6next/t24_misses.py
python -B simulation/v6next/t24_plot.py
```

For full reproduction use a separate clean output location with prior T23 caches and dependencies available. Use the scripts in simulation/v6next in order, t24_views.py, t24_fit.py, t24_policy.py, t24_eval.py lock, then t24_resume.py and t24_eval.py with each split argument (test, matched). Existing weights and reports have overwrite guards. The network is in [human_feasibility.py](../../../models/human_feasibility.py).

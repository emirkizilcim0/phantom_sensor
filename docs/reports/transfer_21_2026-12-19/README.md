# Transfer 21 • Can confidence improve the first search choice?

**Decision.** The original three centers were preserved on all 512 unseen walks. The large-error rule failed. Keep T19 as a research comparator. No changes to installed models or Pygame.

![Predicted and observed large-error risk](confidence.png)

## Standard L routes in 48 new buildings

| First choice unless specified | T19 | T21 |
|---|---:|---:|
| Within 1 m | 16.1% | 17.2% |
| Within 2 m | 38.3% | 39.3% |
| Any of three within 2 m | 67.4% | 67.4% |
| Any of three within 2 m and center clearance >30 cm | 55.7% | 55.7% |
| Median | 2.895 m | 2.868 m |
| P90 | 7.512 m | 7.550 m |
| Over 6 m | 91/384 | 90/384 |

The policy switched 18 first picks. Seven new hits within 2 m came at the expense of three previous hits. The net gain of 1.04 percentage points had a 95% paired building interval of −0.26 to +2.60. The change in misses over 6 m was −0.26 points [−0.78, 0]. P90 rose 0.038 m [0, 0.176]. The rule required a drop of at least 0.30 m, with both P90 and large-miss intervals strictly below zero, and no regression in median or within 1 and 2 m. The validation improvement of five fewer large misses in 160 walks did not transfer reliably.

The large-miss score separated standard walks with AUROC 0.706. Predicted average risk was 22.2%, observed 23.4%. In the lowest and highest predicted quarters, observed risk was 3.1% and 40.6%. Of 90 large errors, 29 had another center within 2 m, while 20 had all three over 6 m away. These counts use truth for diagnosis only. All walks were scored.

T21 first-hit accuracy exceeded the within-building radio shuffle by 10.94 points [4.43, 17.45]. Shuffling the last observation alone cost 5.47 [1.30, 9.90] and shuffling the first two cost 2.86 [−1.04, 6.77]. T19 already gained 10.68 points [4.42, 16.93] over its full shuffle. These effects include walking, range and channel cues. They do not isolate bearing or the value of moving the robot. T14 map only reached 32.3% first and 62.0% any three, with fewer large misses (21.9%).

## Challenge in 16 additional buildings

64 walk pairs met both range gaps <=0.5 m and bearing separation >=90° at the endpoint. Only one of 128 first choices changed. Both systems reached 27.3% first, 59.4% any three, 5.36 m median, 7.74 m P90 and 41.4% over 6 m. T21 predicted 29.0% average large-miss risk, with AUROC 0.559. Its first-hit confidence AUROC was 0.485. A public reliability display would be premature.

The matched partner swap benefit for T19 was 1.56 points [−4.69, 7.81], inconclusive. For T21 it was the same, with early-only −0.78 [−3.91, 1.56] and last-only +0.78 [−3.91, 4.69]. The earlier T20 effect was not confirmed. Following [independent review](../transfer_20_2026-12-19/REVIEW.md), a separate diagnostic checked segment timing. At the final body placement only 14 pairs met all conditions, and 29 met them on mean gaps and mean separation across the last half second. On the 14-pair subset T21 full-swap benefit was −3.6 points. This small subgroup is descriptive. Match future walks at both placement and target times.

## Method and files

Five shared candidate networks learned hit and miss probabilities and distance from frozen T19 and T20 predictions, local features, ranks and inter-center distances. Supervision used 1,312 prior development walks in 164 buildings, with overlap with upstream model development. Validation used 20 new buildings for checkpoint and ordering selection. The validation-only grid selected 0.25 risk weight, 0.05 score margin and zero minimum risk. The policy moves a candidate to the front and preserves the relative order of the others. No ground-truth labels, prior floor plan, empty measurement or partner IDs enter inference.

Both test sets were created after locking. All 84 new building seeds and rotation/reflection-normalized building and window hashes were disjoint from prior split manifests and one another. Visibility and obstacle audits passed. One never-seen walker, one transmitter and one mobile receiver, three stopped 4 s amplitude observations per simulated walk. The Pygame worker sets noise scale internally using the empty channel. Results are conditional on occupancy, with no claims for hardware, still people or presence detection. Individual intervals use 5,000 paired whole-building bootstrap resamples. Secondary diagnostics are exploratory.

Code is in models/region_confidence.py and simulation/v6next/t21_*.py. Reproduce in an isolated workspace with prior development traces and checkpoints. Run python -B on t21_data.py val, t21_fit.py, t21_eval.py check, t21_data.py test, t21_data.py matched, t21_eval.py test, t21_eval.py matched, t21_review.py review, t21_review.py timing, then t21_plot.py. Outputs are in slam_out/v6_next/transfer_21 and bulky traces under D:/kiroshi_cache/v6_next/transfer_21. The original T19 replay, timing of shuffled inputs and exact region-set checks passed.

Next priority is a controlled comparison of stationary and displaced early Wi-Fi with identical available map information, physically registered poses, equal listening time, and early-only partner swaps. A final-map-only input needs training with that mask. Avoid assigning the final scan to earlier receiver coordinates.

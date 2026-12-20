# Transfer 25 — Direction, ranking and funnel containment
19 December 2026 · Simulation · One hidden walking person

**Decision — retain Transfer 24 as the experimental comparator.** Neither the directional ranking nor the area-matched funnel met the [primary rules](../../../slam_out/v6_next/transfer_25/PLAN.md). No Pygame, tracker or presence model change. The unchanged three-center sets preserve coverage on all 432 walks. The ranking prevented nine severe errors and introduced two on ordinary walks. It prevented two and introduced nine on matched walks.

![Walker location against both predicted sectors](examples.png)

Each panel is the first ordinary example in manifest order for that outcome. These three come from the same building. Stars and walls are ground truth shown after inference. Cases are illustrative and their frequencies in the figure have no statistical meaning.

## What was trained

* Three dense neural models receive three ordered Wi-Fi evidence maps, partial LiDAR, and frozen outputs from earlier models. The loss combines endpoint probability, bearing within 45°, hits, large misses, expected error and paired discrimination on similar-range walks. The dense model supplies the posterior used for funnel prediction.
* The first ranking scheme regressed on validation. A second ensemble of five networks compares the three candidates using their local features, neighborhood averages and shared context. Validation chose this second model for first-choice ranking and confidence. It sees the existing ordered radio features. It cannot replace a candidate.
* T23 supplied 64 training and 16 validation buildings. The selected ranker improved validation bearing and first hits by 2.34 points and reduced errors over 6 m by 1.56 points. Validation funnel containment was 57.0% for the reference, 62.5% at matched area and 92.2% for the high-coverage mode. Decisions were locked before scoring either new split. [Validation addendum](../../../slam_out/v6_next/transfer_25/protocol.md)
* New procedural buildings use 12, 12.5 and 13 m square simulation windows. Each width has 12 ordinary and six matched buildings, eight walks apiece. Larger windows keep the existing walker sampling limits and do not establish long-range capability. Matched walks end at least 90° apart in bearing, with both receiver and transmitter distances within 0.5 m of the paired walk over the last half second.
* One transmitter, one mobile receiver, three four-second listens along two perpendicular one-meter moves, corrected packet timing and only causal scans. The simulated noise generator uses channel amplitude for scaling. Inference receives no empty-room recording or true floor plan. All 432 walks passed visibility and collision checks under the simulated body assumptions. The same procedural generator supplies training and evaluation. No hardware, stationary-person or end-to-end detection claim follows.

## Held-out localization

Bearing means the first center points within 45° of the final walker from the last stop. Three-region coverage means any center within 2 m. All walks count, including low-confidence ones.

| Metric | Ordinary T24 | Ordinary T25 | Matched T24 | Matched T25 |
|---|---:|---:|---:|---:|
| Walks |288|288|144|144|
| Bearing hits |53.5%|55.9%|40.3%|35.4%|
| First center within 1 m |14.9%|14.9%|7.6%|7.6%|
| First center within 2 m |34.7%|35.8%|26.4%|25.7%|
| Median error |3.00 m|2.91 m|4.97 m|5.42 m|
| P90 error |7.87 m|7.54 m|8.78 m|8.62 m|
| Over 6 m |68|61|52|59|
| First center valid |82.6%|82.6%|78.5%|71.5%|
| Any of three within 2 m |63.5%|63.5%|49.3%|49.3%|

The primary targets were at least +3 points for bearing and −3 points for large misses, with intervals excluding zero and protected metrics preserved. Differences below use 5,000 paired whole-building bootstrap resamples. Each interval is marginal.

| T25 minus T24 | Ordinary difference [95% interval] | Matched difference [95% interval] |
|---|---:|---:|
| Bearing, points |+2.43 [−0.35, +6.60]|−4.86 [−11.11, −0.69]|
| Over 6 m, points |−2.43 [−6.25, +0.35]|+4.86 [−1.39, +11.81]|
| P90, meters |−0.329 [−0.756, +0.069]|−0.160 [−0.430, 0.000]|

Changing the first choice affected 24 ordinary and 22 matched walks. Large errors increased at every matched width. The confidence filter retained 258/288 ordinary and 137/144 matched decisions. Among retained ordinary cases, 21.7% exceeded 6 m versus 21.2% expected for random deferral. On the same retained cases T24 had 24.4%. On matched cases T25 had 40.1% versus 41.0% for random deferral and 35.0% for T24. The confidence filter is unsuitable as a general safeguard.

## Funnel predictions

The reference invokes the existing adaptive sector function with T19 heat and the T24 first choice. This measures standalone search performance, excluding Pygame alert gating and prior tracker overrides. Scoring uses the continuous final walker position. Area includes walls and off-window portions. The tight mode maximizes learned probability mass under the reference area for each walk. The wide mode seeks the smallest sector containing 86% of the predicted grid mass, selected on validation for 90% empirical containment. Both include the recommended center.

| Split | Reference | Matched area | High coverage |
|---|---:|---:|---:|
| Ordinary containment |188/288 (65.3%)|187/288 (64.9%)|252/288 (87.5%)|
| Ordinary mean area |33.2 m²|33.2 m²|67.0 m²|
| Ordinary mean width |140°|134°|239°|
| Matched containment |65/144 (45.1%)|74/144 (51.4%)|105/144 (72.9%)|
| Matched mean area |35.0 m²|35.0 m²|70.9 m²|
| Matched mean width |147°|138°|251°|

The area-matched change was −0.35 points [−8.34, +6.94] ordinary and +6.25 [−4.86, +16.67] matched. The 5-point primary target with a positive lower bound failed. Wide coverage costs about twice the area and exceeds 180° on 75.3% and 88.9% of walks respectively. Four ordinary predictions span the full circle. Neither split reached 90%.

Of the 101 ordinary tight misses, 85 fell outside the angle and 16 were within the angle but outside the radial limits. Matched misses split 66 and four. **151 of 171 tight misses fell outside the angle.** The next experiment should test two separated sectors with a shared area budget, keeping the existing three centers and comparing against a single sector and an area-matched radial baseline. This is a hypothesis requiring fresh tests.

## Wi-Fi checks

Ordinary intact bearing accuracy beat within-building swapped sequences by 8.33 points [2.08, 14.58]. On matched walks the difference was zero [−11.81, +11.11]. Ordinary tight containment beat swapped Wi-Fi by 13.19 points [7.29, 19.45]. Masking the first two listens gave 56.3% ordinary bearing and 64.6% tight containment, close to intact. Swapping only the early observations increased ordinary large errors by 5.21 points. Masking is an artificial input. The controls support some ordinary Wi-Fi information but do not establish a general directional advantage from accumulated observations.

## Reproduction and audit

[Outputs, weights and manifests](../../../slam_out/v6_next/transfer_25/) · [Bearing network](../../../models/bearing_fusion.py) · [Comparison model](../../../simulation/v6next/t25_compare.py) · [Evaluation](../../../simulation/v6next/t25_eval.py)

Under simulation/v6next, t25_data.py generated and verified traces on D:/kiroshi_cache/v6_next/transfer_25. Training order was t25_fit.py, t25_policy.py, t25_compare.py, then t25_eval.py lock and t25_eval.py test. Existing output guards prevent overwriting. Use a clean workspace with prior checkpoints and caches for a full reproduction.

The first matched scoring attempt stopped at a center containment assertion before computing scores. [check_edge.py](check_edge.py) measured a maximum excess of 2.22 × 10⁻¹⁶ radians on exact edges. [score_matched.py](score_matched.py) allows 10⁻¹² radians only for the recommended-center assertion. Walker scoring and locked files stayed unchanged. [audit.py](audit.py) independently checked hashes, manifest separation, final packet and target alignment, swaps, candidate identity, localization metrics and continuous inclusion. [plot.py](plot.py) recreates the examples. Both can run from the repository root with python -B and their file paths.

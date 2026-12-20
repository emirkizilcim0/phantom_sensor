# Transfer 19 • Direction, range and position

**Decision.** Wi-Fi supplied measurable directional evidence on these simulated walks. The joint model failed the large-error requirement. Leave the simulator default unchanged.

![Directional and localization results](direction.png)

## Protocol

Three training seeds each for a 16-sector bearing model, an otherwise identical control without the matched-pair loss, an eight-bin receiver-range model and a joint spatial correction model. Both bearing models received the same training batches including matched examples. The range head estimates distance from the robot. The joint network combines the learned angular and range outputs with earlier models' spatial evidence, clearance estimates and the three stopped observations. Auxiliary heads learn the risk of a >6 m miss and a >90° bearing error. No fourth listen or ground-truth data at inference.

Development used 1,312 walks from 164 buildings (T12, T14, T15 training and T14, T15, T17, T18 validation data, overlapping upstream development). T19 used 160 walks from 20 new validation buildings. An evaluator import was corrected after fitting, before test generation. The original lock remains in preflight_lock.json. Only the evaluator hash changed. Planted assignment, tie handling, label isolation and validation replay checks passed.

Tested on 384 walks in 48 additional procedural buildings with the model locked before their generation. Seeds and grid fingerprints were checked against previous T9–18 split manifests. The scheduled visibility and collision audits passed. All walks had one hidden person, one transmitter and one mobile receiver on the same L-route protocol. These are simulated conditional localization results. No presence, stationary-person or hardware performance is implied. Intervals use 5,000 paired whole-building bootstrap draws and describe individual comparisons.

## Results

| Model | Median m | P90 m | >6 m | First within 2 m | Any of three | Clear hit |
|---|---:|---:|---:|---:|---:|---:|
| T12 | 3.63 | 7.65 | 25.8% | 27.3% | 61.2% | 52.6% |
| T14 | 4.17 | 8.14 | 32.3% | 29.7% | 62.8% | 50.8% |
| T15 | 3.98 | 7.70 | 30.5% | 23.7% | 53.6% | 48.4% |
| T17 | 4.09 | 7.72 | 29.7% | 28.6% | 61.2% | 53.1% |
| T18 | 4.17 | 8.14 | 32.3% | 29.7% | 66.7% | 53.9% |
| T19 | 3.90 | 7.99 | 31.0% | 31.3% | 63.5% | 56.0% |

A clear hit requires a center within 2 m and over 30 cm obstacle clearance. T19 improved clear hits by 5.2 points vs T14 [0.8, 9.4]. Overall center clearance fell from 63.5% to 61.6%. T19's first-hit gain of 1.6 points [−1.6, 4.7] and P90 change of −0.15 m [−0.37, +0.10] were uncertain. The required P90 improvement was at least 0.30 m with upper bound below zero. Large errors fell from 124 to 119. T19 reached 31.3% first hits vs 18.5% with all three Wi-Fi observations shifted to a different walker and 19.3% for T14 map-only.

## What the directional result means

The standalone matched-loss model was within 45° for 49.5% of walks vs 40.9% for shuffled Wi-Fi (+8.6 points [3.9, 13.3]). The model without the matched loss scored 50.8%. Standalone receiver-range mean absolute error was 0.85 m vs 1.07 m shuffled. The position output had 1.13 m range error and 46.4% within 45°. Its directional risk head had AUROC 0.714. The lower and upper halves by predicted risk made >90° errors on 18.8% and 38.5% of walks respectively.

The two-direction assignment test supplied the true candidate directions at scoring time. It paired walks differing by at most 0.5 m in robot range and at least 90° in bearing. T19 matched 40/49 pairs across 25 buildings (81.6%, interval 67.9–93.3%). Swapped Wi-Fi scored 55.1%, the control without matched loss scored 83.7%, and aggregating T14 heatmap mass by sector scored 87.8%. The directional evidence test passed, with no demonstrated benefit from the extra loss. This is not an 81.6% direction accuracy in open search.

## Exploratory diagnosis

- In 24 pairs with transmitter-range gaps over 2 m, T19 assigned 23 correctly. Only seven pairs across five buildings matched both transmitter and receiver distances within 0.5 m. T19 got five correct. This small subset cannot establish direction independent of transmitter range.
- Of 119 large joint misses, 96 had bearing error above 90°. Replacing only the estimated range with true range still left 118 large misses. Supplying true bearing instead left zero and put 331/384 within 2 m. This is a privileged error decomposition, not achievable robot performance.
- A useful next test would deliberately generate symmetric hidden positions with similar distances to both endpoints at the final stop, then vary the earlier stop geometry while holding time and packet count fixed. This isolates whether motion resolves directional ambiguity.

## Files

Model code is in models/directional_search.py. Scripts in simulation/v6next run with python -B. Order was t19_data.py val, t19_fit.py, t19_checks.py, t19_data.py test, t19_eval.py, t19_diagnostics.py and t19_plot.py. Reproduce in an isolated workspace. Prior trained checkpoints and traces are required. The locked weights, split manifests, settings, per-walk outputs, diagnostics and test_report.json are in slam_out/v6_next/transfer_19. New traces are under D:/kiroshi_cache/v6_next/transfer_19. No model was installed.

# Transfer 17 • Immediate localization correction

**Decision** Keep the Pygame default. T17 failed the three predeclared promotion checks. The improvement in first hits over T14 was uncertain, and three-region coverage decreased.

![Evaluation of all five models](localization.png)

## Experiment

Train three seeds on 640 hidden walks from 80 earlier T14 and T15 training buildings. These data overlap the training of the frozen experts. Select checkpoints, clearance penalty, error penalty and risk bands on 128 walks from 16 new validation buildings. Freeze before generating 320 walks from 40 additional procedural buildings. The generator checked seed, full occupancy and window fingerprints against T9–16 and the other T17 split. Original scheduled scans and rendered-body collision checks found zero visible or intersecting samples. All scenarios contain one walking target. The evaluation does not measure presence, stationary targets, hardware, end-to-end tracking or multiple-person performance.

T17 uses three four-second observations at L-route stops from one receiver and one transmitter. It combines pose-aligned scan and radio features with earlier model outputs. It learns cell-wise spatial corrections and predicts clearance, distance, 2 m hit and >6 m error. The shared learned coverage layer sequentially ranks three distinct centers against remaining probability mass. Validation chose correction for every case. Ground-truth clearance and coordinates supervise training or evaluation only. No prior plan or empty-room observation enters inference.

T16 answers four seconds later on its 122 flagged walks. Its errors use the position when it answers. T17 never sees that fourth window. Validation replay checked baseline parity, unchanged decisions after perturbing truth and extra observations, risk routing and area limits.

## Fresh test

| Model | Median m | P90 m | >6 m | First within 2 m | Any within 2 m | Clear centers | Clear hit |
|---|---:|---:|---:|---:|---:|---:|---:|
| T12 | 3.17 | 7.69 | 25.9% | 37.8% | 60.9% | 68.8% | 54.1% |
| T14 | 3.57 | 7.92 | 30.6% | 37.2% | 65.6% | 63.8% | 54.1% |
| T15 | 3.48 | 7.69 | 28.4% | 35.3% | 55.0% | 82.3% | 51.3% |
| T16 | 3.81 | 8.33 | 32.2% | 35.0% | 62.2% | 61.4% | 52.5% |
| T17 | 3.38 | 7.76 | 29.1% | 39.1% | 58.1% | 69.6% | 54.1% |

Clear centers require >30 cm obstacle clearance. Clear hit means at least one clear center within 2 m. The fraction of centers on the robot's connected clear floor rose from 52.5% to 59.6% vs T14. Bootstrap 95% intervals resample whole buildings 5,000 times. Reported intervals are individual comparisons.

- P90 change vs T14 was −0.16 m [−0.71,+0.32], short of the required 0.30 m reduction with upper bound below zero. Large misses fell from 98 to 93.
- First hits increased by 1.9 points [−2.2,+6.3]. Three-region coverage dropped by 7.5 points [−13.4,−2.2]. T14 cumulative hits were 119, 164 and 210. T17 had 125, 158 and 186. The third recommendation recovered only 28 more walks versus T14's 46.
- Clear centers improved 5.8 points [−0.3,+12.1]. Clear hits were unchanged.
- T17 first hits exceeded those with within-building shuffled Wi-Fi by 12.8 points [6.3,19.7] and T14 map-only by 11.6 [5.3,17.5]. The shuffled comparison isolates observation alignment more closely. The radio effect is conditional on this simulator.
- Among the 122 warnings T17 first hits were 18.9% vs T14's 21.3%, with median 5.90 vs 6.35 m.

## Smaller search regions

Risk AUROC for >6 m errors was 0.725. Validation risk quartiles assigned 45%, 58%, 70% or 88% of the T12 sector area to the highest-scoring cells. These cells can be disconnected. T17 covered 56.9% at 21.15 m² vs 53.1% at 31.19 m² for the T12 sector, a 32.2% area reduction. The change was +3.75 points [−2.82,+10.31]. T14 covered 61.3% with identical budgets. T17 minus T14 was −4.4 points [−9.1,+0.3]. A conventional narrower T17 sector covered only 41.3% at 19.31 m².

## Exploratory diagnostic

Reordering the same T14 centers using the T17 first-pick score changed 48 first choices. First hits dropped from 119 to 116 and P90 rose to 8.07 m. No deployment. A future experiment should directly supervise the second and third choices on missed targets, holding the first choice fixed.

## Files and reproduction

Scripts are in simulation/v6next. Run with python -B from the repository root. Order was t17_data.py val, t17_fit.py, t17_checks.py, t17_data.py test, t17_eval.py, t17_plot.py, t17_rerank.py. Use an isolated workspace for new runs. The model is models/instant_search.py. Checkpoints, settings, lock, split manifests, per-walk predictions, reports and exploratory results are under slam_out/v6_next/transfer_17. Radio traces are in D:/kiroshi_cache/v6_next/transfer_17. Earlier model and development caches are required.

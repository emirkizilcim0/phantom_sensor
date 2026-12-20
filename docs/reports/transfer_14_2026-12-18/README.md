# Transfer 14 • Hidden walker localization

**Decision** Both frozen promotion checks failed. Keep the current simulator default. T14 improves regional search over matched map-only and shuffled Wi-Fi controls, while its large errors remain too frequent for automatic replacement of T12.

## Experiment

Train three seeds with radio and three without it on 576 walks from 72 procedural buildings (48 fresh plus the 24 original T12 training buildings). Select weights and decoder settings on 96 walks in 12 other buildings. Freeze the models and evaluation before generating 32 additional buildings for 256 test walks. Seeds and rotation/reflection-invariant occupancy fingerprints were checked against the previous T9–12 splits and other T14 partitions. All new splits passed the scheduled LiDAR visibility, route clearance and rendered-body intersection audit.

One hidden walker and one fixed transmitter. One receiver listens for 4 seconds at each of three L-route stops. The model aligns the frozen scan and radio features to the last receiver pose and predicts endpoint density, standing clearance, two-metre hits, large misses and distance. Training uses simulated geometry as labels only. Inputs exclude true body state, prior floor plans and empty-room references. Receiver noise scaling follows T12. The comparison is conditional on an occupied scene. It excludes false alarms, missed presence detections, stationary people, tracker overrides, hardware noise validation and multiple-person association.

## Locked test

| Model | Median | P90 | >6 m | First within 2 m | Any of three within 2 m | Centers clear |
|---|---:|---:|---:|---:|---:|---:|
| T12 | 2.54 m | 6.68 m | 16.4% | 42.6% | 71.5% | 74.0% |
| T14 | 2.31 m | 7.09 m | 17.6% | 42.2% | 74.2% | 69.4% |
| T14 map-only | 3.07 m | 6.52 m | 14.8% | 31.3% | 62.9% | 72.9% |
| T14 shuffled Wi-Fi | 3.33 m | 7.48 m | 22.3% | 30.9% | 60.9% | 69.4% |

Unweighted walk percentages. Paired 95% intervals resample buildings 5,000 times. T14 minus T12 P90 was +0.41 m [−0.34,+0.79], missing the required reduction of at least 0.30 m with a negative upper bound. The three-region gain was +2.7 points [−3.1,+8.6]. Only 62.5% had a hit with a clear center versus T12's 63.3%. Clearance requires more than 0.30 m. The validation-selected full decoder assigned zero direct weight to the error penalty. Auxiliary supervision stayed active.

First-choice improvement over independently trained map-only was +10.9 points [3.9,18.0]. Permuting all three radio observations together to the next walk in the same building reduced first-choice hits by 11.3 points [5.1,18.4]. These controls support a spatial Wi-Fi contribution in this simulator. Comparisons are individual intervals and do not establish performance in real buildings.

## Smaller search area

| Search display | Mean m² | Contains endpoint |
|---|---:|---:|
| Original T12 sector | 31.49 | 64.8% |
| T12 priority cells | 21.86 | 69.5% |
| T14 priority cells | 21.86 | 72.3% |
| T14 sector at 70% angular width | 20.43 | 54.7% |

The cells can form separate islands and extend outside the sector. The budget is rounded down to whole 0.36 m² cells. The T14 priority gain vs sector was +7.4 points [1.2,14.1], but only +2.7 points [−2.3,7.8] vs same-budget T12. The narrower sector lost 10.2 points [−15.6,−3.9]. Retain the existing optional T12 focus display.

## Error warnings

The locked error head ranked misses beyond 6 m with AUROC 0.779. Brier score was 0.127 vs 0.145 for a constant test prevalence. An exploratory follow-up used the median validation risk (0.23365) as a warning threshold after aggregate test results were known. It would warn on 112/256 walks and flag 36/45 large misses. The other 144 had median 1.70 m, P90 5.00 m, 9 large misses and 88.2% three-region coverage. T12 on those same 144 had median 1.72 m, P90 4.45 m and 84.7% three-region coverage. This is selective reporting of lower-risk cases. Confirm the threshold independently before deployment.

## Reproduction

Scripts live in simulation/v6next. Run with Python -B from the repository root. Original order was t14_data.py train val, t14_fit.py smoke, t14_checks.py, t14_fit.py train, t14_data.py test, t14_eval.py and t14_selective.py. The fit and evaluation scripts guard against overwriting locked results. Use a separate workspace for a new run. The T12 training feature cache and previous model checkpoints are required.

The manifests, validation settings, focus.pt, lock.json, test_predictions.npz, test_report.json and warnings.json are under slam_out/v6_next/transfer_14. Room and radio caches are under D:/kiroshi_cache/v6_next/transfer_14. The next test should prioritize a clear, reachable first recommendation and a separately validated warning mode.

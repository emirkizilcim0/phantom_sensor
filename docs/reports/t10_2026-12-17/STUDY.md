# Transfer 10 · Independent simulation test

17 December 2026 · [Protocol and validation decisions](PLAN.md) · [Checkpoint hashes](lock.json) · [Paired results](results.json) · [Building counts](buildings.csv) · [Predictions](predictions.npz)

## Test results

First and any refer to the centre of a 2 m search disc covering the person. Clear means the centre has more than 0.30 m of floor clearance. Clear hit means at least one of three centres satisfies both conditions. Hit rates balance signs of the lateral coordinate. Distances are first-choice errors in metres. Other rates are unweighted. Shuffled metrics average all nine cyclic reassignments within each building and transmitter placement.

| Method | First | Any | Clear | First clear | Clear hit | Median | P90 | Over 6 m |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Previous fusion | 32.5% | 63.2% | 55.2% | 57.3% | 38.9% | 3.14 | 7.88 | 24.2% |
| Gated fusion | 32.3% | 62.4% | 64.0% | 65.4% | 43.4% | 3.11 | 7.36 | 20.8% |
| Unrestricted radio | 33.0% | 63.8% | 63.4% | 68.1% | 45.5% | 3.25 | 7.71 | 23.3% |
| Scan only | 24.4% | 55.3% | 59.7% | 62.5% | 38.6% | 3.43 | 7.33 | 19.6% |
| No large-error penalty | 32.5% | 62.5% | 63.1% | 61.7% | 43.6% | 3.16 | 7.49 | 22.7% |
| Gate with original decoder | 33.1% | 63.3% | 54.2% | 57.5% | 40.5% | 3.10 | 7.59 | 22.1% |
| Shuffled radio | 23.2% | 52.1% | 64.0% | 65.4% | 35.6% | 3.83 | 7.40 | 24.8% |

## Gated fusion minus each comparison

Values are differences in percentage points except P90 in metres. Brackets give paired 95% intervals from 10,000 building resamples. Negative changes in P90 and errors over 6 m are favourable.

| Comparison | First | Any | Clear | Clear hit | P90 | Over 6 m |
|---|---:|---:|---:|---:|---:|---:|
| Previous fusion | -0.23 [-3.46, +2.67] | -0.73 [-4.61, +2.58] | +8.82 [+2.71, +14.86] | +4.50 [-1.39, +10.11] | -0.51 [-0.98, -0.31] | -3.33 [-6.04, -0.83] |
| Unrestricted radio | -0.73 [-2.94, +1.09] | -1.40 [-4.14, +1.66] | +0.62 [-3.12, +4.17] | -2.07 [-5.50, +1.28] | -0.35 [-0.73, -0.03] | -2.50 [-5.21, -0.21] |
| Scan only | +7.90 [+3.91, +12.02] | +7.12 [+2.98, +11.14] | +4.31 [-3.47, +13.26] | +4.82 [-3.18, +13.73] | +0.03 [-0.44, +0.86] | +1.25 [-4.17, +7.71] |
| No large-error penalty | -0.23 [-2.82, +2.10] | -0.12 [-2.73, +2.34] | +0.97 [-0.69, +2.71] | -0.18 [-3.22, +2.80] | -0.13 [-0.46, -0.01] | -1.87 [-2.92, -0.83] |

## What changed

The previous radio and scan networks stayed frozen. Three small learned gates use the disagreement and confidence of those networks, their spatial predictions and transmitter distance from the robot. Training uses endpoint log loss and a continuous target for how much Wi-Fi reduces expected distance to the person. The gate attenuates the radio adjustment before selecting centres. Its weights are model decisions and do not measure the probability of a correct location.

The 10th, median and 90th percentile weights were 0.42, 0.49 and 0.98. On 93 observations with identical simulated occupied and empty amplitudes, mean weight was 0.47, compared with 0.64 elsewhere. This diagnostic uses simulator truth only for analysis.

The new standing networks use the spatial detail of the noisy scan to estimate centre clearance. A risk layer estimated from training offsets penalizes long distances on the first choice. Two preliminary decoders were evaluated only on validation. The final settings were clearance weight 0.55 and risk weight 1.5. The same settings were used on every fresh building.

## Scope

The gate trained on 24 new buildings with three noise draws. Clearance training used 160 additional buildings plus 184 earlier training layouts. Eight validation buildings determined settings. The [24 new buildings](test.json) were generated after locking the models. Occupancy hashes and window fingerprints were checked across splits, including rotations and reflections. Each test building supplied ten distinct hidden walks observed separately with two different transmitter placements. The 480 observations represent 240 walks in 24 independent buildings. No earlier test set was used for training.

One stopped receiver sees a noisy scan, the registered transmitter position and four seconds of amplitude. The [geometry audit](geometry.json) checked all 96,000 distinct test trajectory samples for LiDAR visibility and body intersections. No empty-room measurement or prior floor plan is supplied to the predictor. The same simplified Pygame radio simulation, wood-box person and assumed noise remain limitations. The test measures occupied, walking scenarios. It cannot establish hardware accuracy, presence false alarms, still-person tracking or navigability of a path to a centre.

## Reproduction

Models, protocols and archives are under slam_out/v6_next/transfer_10. Simulation caches are on D under kiroshi_cache/v6_next/transfer_10. The scripts in simulation/v6next are t10_data.py for generating layouts and renders, t10_model.py for training, t10_eval.py for locked evaluation, and report_transfer10.py for regenerating this record without new tests. The historical T9 checkpoints are also needed. Do not reuse the test buildings as fresh confirmation after changing the model.

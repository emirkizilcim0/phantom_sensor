# Transfer 29 methods

## Question

Can a learned adjustment to the first recommendation increase the number of locations that are both physically plausible and close to the hidden walker? The Pygame T26 single funnel and the other two search points remain fixed. Transfer 29 is an offline simulation experiment. The primary endpoint is the fraction of all occupied walks where point 1 has more than 30 cm clearance and lies less than 2 m from the true final position. Clearance tests the simulated floor and obstacle map. It does not certify a safe path to that point.

## Training

* The development split from Transfer 23 has 64 training and 16 validation buildings. Each building supplies eight never-seen walks. The earlier base stack remains frozen.
* Four building folds produce training examples for the new correction model. Each fold holds out 16 buildings. The clearance network trains on the other 48 including their additional view data. The sector posterior trains on the other 48 with two initializations. The held-out examples use both cross-fitted outputs. Hashes of these intermediate files are part of the evaluation lock.
* Each mission yields 289 possible locations at 30 cm spacing centered on the incumbent. A learned scorer sees the upstream Wi-Fi, geometry, map and scan features at each candidate, pooled spatial context, probability mass at multiple distances and distances from the receiver and other proposals. The network jointly estimates a clear hit, clearance, recall at 1 and 2 m, large-error risk, distance, nonredundant coverage and the probability of gaining or losing a hit or clearance relative to the incumbent.
* Training uses 32 walks per step, sampling 47 admissible locations per walk plus the incumbent. Five initializations train for 600 steps each. Development loss selects checkpoints at steps 160, 140, 220, 240 and 100. The decision rule combines predicted changes and penalizes disagreement, large errors and displacement. Every candidate must be inside the fixed sector and grid, and more than 59 cm from both alternatives.
* The validation comparison tested 32 distinct nontrivial policies. The selected policy limits displacement to 0.61 m (effectively 0.60 m on this grid). At least four of five networks must favor the move. The estimated joint gain must exceed 0.02, and the candidate must pass risk and uncertainty checks. Otherwise the original point stays. The 128 validation walks yielded 14 changes, three additional clear hits and zero losses. All decisions and weights were locked before scoring fresh buildings.

## Evaluation

The new windows measure 12, 12.5 or 13 m per side. One mobile receiver travels two perpendicular 1 m legs with three four-second amplitude observations of a single transmitter. The packet indices at each stop end are 399, 1099 and 2024. The target is the final hidden position relative to the final receiver. Full-map and clearance information are used only in data generation, training labels and scoring. The background signal sets simulation noise scale. Inference has no empty-room reference, prior floor plan or hidden coordinates.

There are 36 new ordinary buildings and 18 new range-matched buildings. Each contains eight mission replays with a single walker. The paired walkers in the challenge are separated by at least 90° as seen from the receiver, with distances to both radios matching within 50 cm across the final half-second. The generator checks visibility, route clearance, collisions and timing. This test conditions on occupancy. Alert recall and simultaneous multi-person tracking require separate studies.

A full Wi-Fi swap exchanges the radio feature streams within a building and reruns the entire stack. A second swap fixes the original sector and three points and changes the radio-derived inputs to the correction alone. Swaps pair the two matched walks in the challenge. Ordinary walks use a six-slot cyclic shift. All primary results include unchanged recommendations. Intervals use 5,000 paired building resamples. The post-scoring audit also checks how many misses could have been fixed by a perfect selector with access to the hidden map and target. That diagnostic is an upper limit for the tested grid, unavailable to the deployed system.

## Reproduction

[Plan](../../../slam_out/v6_next/transfer_29/PLAN.md) · [Lock](../../../slam_out/v6_next/transfer_29/lock.json) · [Validation](../../../slam_out/v6_next/transfer_29/val_report.json) · [Operating point](../../../slam_out/v6_next/transfer_29/choice.json)

In a clean copy with earlier artifacts and the plan present, run the following scripts from the project root. The generator and training sequence can run concurrently. Do not overwrite completed run files. Radio caches reside in `D:/kiroshi_cache/v6_next/transfer_29`.

```powershell
python -B simulation/v6next/t29_data.py
python -B simulation/v6next/t29_oof.py
python -B simulation/v6next/t29_fit.py
python -B simulation/v6next/t29_policy.py
python -B simulation/v6next/t29_eval.py lock
python -B simulation/v6next/t29_eval.py test
python -B simulation/v6next/t29_eval.py matched
```

To recheck the completed run and regenerate the chart, use these commands.

```powershell
python -B docs/reports/transfer_29_2026-12-20/audit.py
python -B docs/reports/transfer_29_2026-12-20/plot.py
```

# Transfer 09 · Hidden walker localization in new buildings

17 December 2026 · [Study plan](PLAN.md) · [Frozen models and settings](lock.json) · [Results](test_results.json) · [Building counts](buildings.csv) · [Predictions](predictions.npz)

**The learned search generator passed its coverage rule.** The complete system found the hidden walker within 2 m with one of three centres in 66.3% of cases. The radio comparison remains inconclusive against the stronger new scan model. The Pygame defaults stay unchanged.

![First-choice and three-region results on the independent test](localization.png)

## Outcomes

Each region is a 2 m radius around a proposed centre. The first proposal is also the point estimate. The hit rates below give equal weight to the two signs of the target's lateral coordinate. Distances are unweighted across observations. Shuffled rows average the metrics of all nine nonidentity cyclic shifts of the ten walks within a building and transmitter placement.

| Method | First within 1 m | First within 2 m | Any of three within 2 m | Median error | P90 error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous T4 generator | 5.9% | 22.6% | 53.9% | 4.36 m | 7.53 m |
| New scan model | 8.4% | 29.1% | 62.8% | 4.10 m | 7.70 m |
| New scan plus Tx geometry, radio masked during training | 8.4% | 29.1% | 62.8% | 4.10 m | 7.70 m |
| Wi-Fi without near/far supervision | 10.6% | 33.2% | 66.3% | 3.74 m | 8.01 m |
| **Wi-Fi with near/far supervision** | **10.9%** | **33.9%** | **66.3%** | **3.84 m** | **8.04 m** |
| Same model with shuffled Wi-Fi | 7.1% | 23.1% | 53.3% | 4.83 m | 7.95 m |
| Same model with no-person Wi-Fi | 6.6% | 21.4% | 52.3% | 5.40 m | 8.18 m |

The matched map and transmitter control learned nearly uniform adjustments in the within-stop task. It made the same first choices as the scan model. No-person Wi-Fi substitutes the simulated empty channel as a negative control while retaining the occupied mission's target for scoring. This study cannot measure presence recall or false alarms.

### Paired comparisons

We resampled complete buildings 10,000 times. All walks, transmitter placements and methods for a building travel together. Entries are percentage-point differences with 95% bootstrap intervals.

| Comparison | First within 2 m | Any within 2 m |
| --- | ---: | ---: |
| New scan minus T4 | +6.44 [+1.22, +12.15] | **+8.95 [+2.27, +16.41]** |
| Full fusion minus T4 | +11.29 [+5.47, +17.53] | +12.40 [+5.12, +20.29] |
| Full fusion minus new scan | **+4.85 [−1.56, +10.57]** | +3.45 [−3.13, +10.14] |
| Full fusion minus shuffled | +10.80 [+6.78, +15.01] | +12.95 [+8.26, +18.01] |
| Full fusion minus unsupervised-distance variant | +0.71 [−0.61, +2.11] | −0.02 [−2.81, +2.66] |

The frozen rule requires a gain of at least five points with a positive lower bound. The new generator passes for coverage. The supervised radio model falls short against the new scan control. Shuffling affects its predictions substantially. The small gap between the two radio variants leaves the incremental value of the extra supervision unresolved.

In raw counts the new scan model got 138/480 first choices right. Fusion corrected 63 of its errors but lost 39 hits, ending at 162/480. It improved counts in 18 buildings, tied in three and worsened in three. The worst regression was ten lost hits out of 20 in W9_4522. This illustrates why uncertainty is assessed by building. All buildings remain in the result.

### Where the signal helps

- Near/far classification used a 3.5 m boundary around the active transmitter. After excluding the ±0.3 m boundary band, 416 observations remained. Balanced accuracy was **74.6%** [69.9%, 79.2%], AUC 0.794, near recall 66.5% and far recall 82.8%. This is a binary distance category.
- Descriptive first-choice accuracy for near targets rose from 31.0% to 47.7% (155 observations). For far targets it rose from 26.4% to 28.4% (261 observations). All 480 were used in the main localization analysis.
- On 99 observations the clean amplitude trace exactly matched the empty channel. First-choice hits on this subgroup fell from 28.3% to 24.2%. This subgroup uses simulator truth for auditing only.
- The first transmitter placement yielded 30.0% first-choice hits with fusion and the second 37.5%, compared with 28.8% without radio on either placement. These subgroup rates are unweighted and exploratory.

## What changed

1. The proposal model learns an endpoint distribution and standing-clearance score on a 24 × 24 grid from a single noisy scan. A convolution fitted to training offsets estimates how much probability a region covers. The decoder discounts probability already covered before selecting the second and third centres. No larger search radius is granted.
2. The radio network learns from the four-second, 400 × 52 amplitude stream. It learns to match the walker to the correct endpoint among ten walks with the same receiver, transmitter and scan. A second loss supervises the near/far logit. The fusion scorer uses that logit, the radio embedding and candidate geometry to adjust the scan distribution before the three proposals are chosen.
3. The supervised ensemble uses three seeds and the 450-step checkpoints selected by validation endpoint log loss. The near/far reporting threshold was chosen on validation. Its hard threshold plays no role in generating the regions. The three scan networks were trained from scratch. [Validation scores](validation.json) and [model hashes](lock.json) were recorded before generating test layouts.

## Independence and realism

Training used 24 fresh layouts with radio, 160 more for scan training, and supplemental walking data from the 16 earlier T8 development layouts. The additional scan targets use samples of feasible hidden floor alongside walking endpoints during training. Validation used eight fresh layouts. The [24 test layouts](test.json) came from a separate seed range after the model lock. Occupancy fingerprints were checked across partitions, including rotations and reflections. These are new simulated buildings from the same generator family. The previously reserved T8 confirmation range was left untouched.

Each new radio layout used ten hidden walks. The same walks were observed separately with each of two transmitter placements at least 1.5 m apart. There was one active transmitter and one stopped receiver per observation. This gives 240 distinct test walks and 480 observations. The model gets a single scan, registered transmitter position and amplitude. It receives neither a prior floor plan nor an empty-room measurement. The worker's background supplies the simulated 2% receiver noise scale and the negative control only.

The [independent geometry audit](geometry.json) found zero LiDAR exposures and zero body intersections across the 96,000 unique test trajectory samples. The 0.36 m visibility envelope exceeds the simulated body footprint. The Pygame worker still uses a wood box, 0.5 s segments, 200,000 rays, depth 5 and assumed noise. The results are specific to walking, occupied scenes, the stationary receiver and this simulator. They do not validate real hardware, stationary-person detection or continuous tracking.

## Limits and next decision

Coverage measures proximity to a search centre. It does not guarantee a navigable destination. Only 56.5% of the fusion centres had more than 0.30 m of floor clearance, versus 65.3% for T4. Requiring at least one centre to be both clear and within 2 m gave 226/480 observations with fusion, 210 with the new scan model and 194 with T4. The worst tenth of first-choice distances also increased. No model was installed.

The next development experiment should train a reliability gate to fall back to scan evidence under weak amplitude changes and penalize physically invalid centres. Track clearance and P90 alongside hit rate. Use another fresh set for any subsequent confirmation. The buildings in this report have been evaluated.

## Reproduction

Run from the project root with the project Python environment. All scripts below are in `simulation/v6next/`. The raw caches are under `D:/kiroshi_cache/v6_next/transfer_09` and model checkpoints are under `slam_out/v6_next/transfer_09`. Keep the locked run intact.

- `t9_data.py` contains the plans, original worker adapter and resumable rendering.
- `t9_search.py` trains the proposed regions. `t9_fusion.py` trains the matched models and exposes `infer` for four-second stopped observations.
- `t9_eval.py` selected the validation settings and scored the test once.
- `python -B simulation/v6next/check_transfer09.py replay` verifies model hashes, recomputes the hit rates and replays inference on all 480 saved observations. All first, second and third picks agreed, with maximum near-probability deviation below 0.000001.
- `python -B simulation/v6next/report_transfer09.py` rebuilds the figure and per-building table from saved predictions.

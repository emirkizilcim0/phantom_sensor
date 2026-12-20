# Transfer 12 · A moving receiver and a hidden walker

18 December 2026 · [Study plan](PLAN.md) · [Methods and replay](METHOD.md) · [Model and code hashes](lock.json) · [Weight backup](weights.zip)

**Median error improved. First-choice accuracy did not clear the predeclared rule.** The mobile model reached 3.03 m median error, down from 4.17 m for Transfer 10 at the same final stop. The reduction against staying at the final stop for all three listens was 0.73 m. These are secondary outcomes. The first-choice improvement against staying put remains uncertain. The simulator default and UI are unchanged.

![Comparison at the final stop](results.png)

## Independent test

The [test manifest](test.json) contains 24 new simulated buildings and 192 distinct 20.25-second walks. The robot followed a scripted L with two 1 m legs. Every observation used the same fixed transmitter in that mission and one receiver. The stationary control replayed the same walker at the same times, with the receiver at the final spot throughout. All comparisons shared the last four seconds of observations exactly.

| Method | First within 1 m | First within 2 m | Any within 2 m | Median | P90 |
|---|---:|---:|---:|---:|---:|
| Final scan alone | 5.3% | 21.3% | 56.0% | 4.70 m | 7.17 m |
| Transfer 10 at final stop | 9.2% | 26.8% | 61.3% | 4.17 m | 7.39 m |
| Transfer 12 at final stop only | 9.1% | 26.2% | 59.6% | 4.26 m | 7.24 m |
| Three stationary listens | 10.2% | 32.1% | 60.2% | 3.75 m | 7.42 m |
| Last two mobile stops | 11.7% | 35.1% | 64.7% | 3.42 m | 7.45 m |
| All three mobile stops | **12.8%** | **33.3%** | **60.4%** | **3.03 m** | **7.32 m** |
| Earlier radio shuffled | 9.8% | 29.6% | 57.0% | 3.55 m | 7.25 m |

### How much did earlier observations help?

Differences below compare the mobile three-stop model with each control using 10,000 paired resamples of buildings. Intervals are 95% bootstrap intervals. First-choice gains are percentage points. Positive median reductions mean smaller errors.

| Control | First-choice gain | Median reduction |
|---|---:|---:|
| Transfer 10 | +6.46 [−0.13, +13.24] | 1.14 m [0.25, 1.72] |
| Transfer 12 final only | +7.03 [+0.09, +14.67] | 1.23 m [0.33, 2.11] |
| Stationary | +1.15 [−4.58, +7.14] | 0.73 m [0.04, 1.45] |
| Last two stops | −1.84 [−5.56, +1.48] | 0.39 m [−0.12, 0.90] |
| Shuffled earlier radio | +3.64 [−0.30, +7.83] | 0.52 m [−0.01, 1.18] |

The history rule requires at least five points of improvement with a positive lower bound over both single-stop controls. The lower bound versus Transfer 10 crosses zero. In raw counts mobile search rescued 21 Transfer 10 misses and lost eight hits. It rescued 14 stationary misses and lost 11 hits. The mobility rule also required a positive lower bound on first-choice gain over stationary listening.

The shuffle keeps earlier scans and the final observation. Its uncertainty means the gain cannot be attributed confidently to matching earlier Wi-Fi alone. The two-stop row is exploratory. It suggests testing whether old observations become stale, with a new confirmation set before changing the default. No test set comparisons were used to choose a checkpoint.

### Limitations for a demonstration

The mobile model still missed by over 6 m on one quarter of walks. Of the proposed centres, 71.4% had more than 0.30 m of floor clearance. A clear centre within 2 m was available in 54.6% of cases. None of these percentages estimates the probability of detecting a person in an unknown occupied or empty room. The experiment conditions on a single walker already being present.

The hidden area common to all stops restricted movement. Median displacement between the first and last endpoints was 1.09 m. In the 40 walks with at least 2 m displacement, unweighted first-choice hits were 37.5% mobile, 32.5% stationary and 25.0% with Transfer 10. Among the other 152 they were 31.6%, 30.9% and 26.3%. Treat these as descriptive subgroups.

### Verification

The [geometry audit](audit_test.json) recorded no LiDAR exposure or body intersections and a minimum 0.35 m of route clearance. A streaming adapter reproduced all three choices for one walk per test building using a translated map origin. Maximum absolute heatmap difference was below 0.000001. The scripts verified pose registration, causal prefixes, the common last input and scoring from archived predictions.

[Full paired statistics](test_results.json) · [Per-building counts](buildings.csv) · [Saved predictions](test_predictions.npz) · [Validation results](val_results.json)

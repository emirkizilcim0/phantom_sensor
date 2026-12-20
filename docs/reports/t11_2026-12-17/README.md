# Transfer 11 · Consecutive Wi-Fi observations for hidden walkers

17 December 2026 · [Pygame commands and design](USAGE.md) · [Plan](PLAN.md) · [Model hashes](lock.json) · [Model backup](search_models.zip) · [Building counts](buildings.csv) · [Full results](test_results.json)

**Keep temporal search experimental.** Earlier observations helped select the first region. The gain fell below the five-point requirement. With all three regions available, performance was essentially unchanged. The default Pygame mode remains in place. Transfer 10 and temporal search are both available as options.

## Localization at eight seconds

These results compare the same targets in [24 fresh simulated buildings](test.json). Each building has ten hidden walks, each repeated at two transmitter placements in separate runs. The 480 occupied observations represent 240 distinct walks. The receiver remained stopped. The test also includes 480 empty observations. All 192,000 trajectory samples passed the hidden and collision checks.

First and any are side-balanced hit rates within 2 m of a region centre, conditional on an occupied observation. They include walks that received no alert. P90 and median refer to the first centre. Clearance measures the fraction of centres with over 0.30 m of free floor.

| Spatial input | First | Any of three | Median | P90 | Clearance |
|---|---:|---:|---:|---:|---:|
| Scan without radio | 19.0% | 49.9% | 4.09 m | 7.12 m | 62.5% |
| Temporal model with shuffled radio | 18.8% | 48.9% | 4.53 m | 7.60 m | 60.4% |
| Transfer 10 | 26.0% | 59.1% | 4.23 m | 7.55 m | 62.8% |
| Temporal model with last window only | 26.2% | 60.2% | 4.19 m | 7.55 m | 62.8% |
| Temporal model with all windows | **27.9%** | **59.4%** | **4.13 m** | **7.64 m** | **60.4%** |

The paired first-choice gain over Transfer 10 was +1.93 percentage points (95% interval +0.15 to +4.23). Against the same network deprived of history it was +1.78 points (+0.62 to +3.36). Both upper bounds fall below the required five points. Against the scan alone the gain was +8.93 points (+5.64 to +12.92). The gain over Transfer 10 for any-region coverage was +0.39 points (−2.37 to +2.97). Intervals resample whole buildings including both transmitter placements, 5,000 times. The shuffled row averages all nine nonidentity cyclic shifts within placement.

## Walking alerts and the funnel

| Configured alerts | Walker recall | False alerts | Alert and any region covers | Funnel contains walker | Mean funnel area |
|---|---:|---:|---:|---:|---:|
| Existing alert + T10 | 38.5% | 0.0% | 27.6% | 44.6% | 29.83 m² |
| Temporal, last window only | 40.2% | 3.3% | 30.9% | 47.1% | 30.48 m² |
| Temporal, full history | 45.4% | 4.4% | 34.0% | 47.5% | 29.87 m² |

The full model caught 218/480 walkers with 21/480 false alerts. The existing walking detector caught 185/480 with zero observed false alerts. The alert-and-coverage gain of +6.38 points (+2.86 to +11.15) includes this operating-point change. The funnel area barely changed. The table measures the sector on all occupied walks. With an alert also required, sector coverage was 25.6% for temporal search and 20.6% for T10.

A [common validation target](matched.json) of 5% false alerts gave 43.8% recall at 1.7% actual false alerts for the existing detector and 45.4% at 4.4% for temporal search. In a separate descriptive comparison, scoring each method at exactly 24/480 false alerts on the test set gives 46.7% recall for the existing detector, 46.0% for temporal and 41.3% for the last window only. This uses the 24th highest empty score for each method after the veto. Those test thresholds are for analysis only. The comparison does not establish better presence detection at equal false alarms.

## Checks and limits

The software checks exercised both Pygame modes using a recorded training walk, including all nine updates, display toggles, funnel alignment and driving resets. Replaying 72 sampled timelines across the 24 test buildings reproduced the saved activity scores to within 0.000001 and matched both modes' region choices for the occupied samples. The [prediction archive](test_predictions.npz) preserves the complete results.

The benchmark scores the stopped walking assistant at the final observation, using one noisy scan, a known transmitter pose and 100 Hz amplitude. It applies the interference veto at the decision time (three occupied vetoes and zero empty). In interactive use a veto also clears temporal history. The live tracker may keep a track as first choice, suppress the assistant or change the scan estimate. The table does not describe full tracker accuracy or mission-level false alarms over repeated updates.

The simulator uses the original simplified body, fixed noise convention and perfectly static empty scenes. Walking and empty outcomes here do not establish performance for breathing-only people, hardware, multiple people or movement between stops. Keep these test layouts out of any future confirmation. Focus further experiments on the quality of the first region and on detection in dynamic empty scenes before changing a default.

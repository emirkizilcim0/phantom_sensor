# Transfer 16 • A second listen for uncertain hidden walkers

**Decision** Keep the installed simulator unchanged. The learned update improved typical error in this sample but did not meet the first-choice evidence criteria. The extra radio observation had little first-choice advantage over running the update on the existing observation.

## Design

T14 predicts three search centers from three four-second amplitude observations on an L route. The fixed T15 primary warning rule decides whether to wait at the last position for another four seconds. When flagged, a three-seed convolutional model uses the original and refreshed T14 predictions and radio features to update the endpoint distribution, with auxiliary clearance and error supervision. Otherwise all T14 recommendations are unchanged. The learner was trained on all 256 extended T15 training walks with double weight for flagged walks, then selected on 96 extended T15 validation walks (24 flagged). These are development data shared with earlier stages. Validation utility favored the learned update over simply replacing the last four seconds. Both had lower validation first-choice accuracy than retaining the old prediction on flagged walks.

Models, rules and evaluation were locked before selecting 32 new procedural buildings. Fingerprints and seeds were checked against T9–15 splits. Each building contains eight walks. The final four seconds continue the original walk at 0.55–0.90 m/s, constrained to remain hidden and inside the search domain. The original scan audit found zero visible test cases and zero body intersections. Additional paths passed clearance, box and visibility checks. One moving receiver, fixed transmitter, no prior floor plan or empty-room observation for inference. The simulator uses background magnitude for the receiver noise scale.

## Locked evaluation

T15 flagged 98 of 256 walks in 22 of 32 buildings. Mean extra listening was 1.53 seconds. Median endpoint displacement during the wait was 1.27 m. Metrics below use the walker's position at the time the method answers. First and any-three denote the fraction with a center within 2 m. Percentages count walks equally.

| Method | Median | P90 | First | Any three | Over 6 m | Clear centers |
|---|---:|---:|---:|---:|---:|---:|
| T14 immediately | 3.26 m | 7.63 m | 37.9% | 68.4% | 27.0% | 64.2% |
| T16 on warnings | 2.52 m | 7.39 m | 41.4% | 69.1% | 23.0% | 63.3% |
| T16 always | 2.83 m | 7.49 m | 35.9% | 65.2% | 21.9% | 59.6% |

The conditional policy had 106 first hits vs 97, 177 any-three hits vs 175, and 59 errors over 6 m vs 69. P90 change was −0.24 m (paired 95% interval −0.80 to +0.22 m). Clear centers require 30 cm clearance. At a common final time across all walks, holding T14 had 3.44 m median and 33.6% first hits vs 2.75 m and 36.7% for the conditional policy.

### Matched time for the 98 flagged cases

All rows score against the same endpoint after the wait.

| Method | Median | First | Any three | Over 6 m |
|---|---:|---:|---:|---:|
| Hold T14 | 5.16 m | 17/98 | 49/98 | 36/98 |
| Refresh T14 last window | 5.05 m | 19/98 | 50/98 | 34/98 |
| Update with another walk's fourth window | 4.58 m | 22/98 | 41/98 | 31/98 |
| Update with repeated third window | 4.10 m | 24/98 | 50/98 | 31/98 |
| Update with actual fourth window | 3.44 m | 25/98 | 50/98 | 28/98 |

The first hit gain was +8.2 percentage points vs holding T14 (−1.0 to +18.3), +3.1 vs shuffled (−4.6 to +10.7), and +1.0 vs repeated (−3.8 to +5.3). The first two lower bounds needed to be positive. Paired intervals use 5,000 whole-building bootstrap draws. Comparisons are individual, without family-wise correction.

## Exploratory follow-up

Reusing the third observation on warned cases and answering immediately gave 2.92 m median, 7.30 m P90, 40.6% first hits and 69.1% any-three. Waiting yielded two additional first hits, with no net change in any-three. This comparison was added after the locked evaluation. It needs independent confirmation. The next experiment should train a dedicated immediate correction for the high-error cases rather than assuming a second listen is necessary.

## Reproduction

The simulator study covers single hidden walkers in procedurally generated buildings. No empty missions, stationary people, actual ESP32 data or end-to-end tracker overrides were evaluated. T15 warning quality may differ because it originally predicted risk for its own recommendations.

Scripts in simulation/v6next run with python -B. Order was t16_data.py train val, t16_fit.py, t16_checks.py, t16_data.py test, t16_eval.py and t16_replay.py. Original training extensions used the .46 m hidden mask and .36 m full-path beam check. A redundant final-heading visibility check was added before generating fresh test paths. T16 only reads previous training and validation caches. Rerun the full procedure in a separate workspace to preserve the locked results. The replay checks can be run against the saved weights. The update network is in models/listen_update.py.

Weights, reports, split lists, lock hashes and per-walk predictions are in slam_out/v6_next/transfer_16. Large traces are in D:/kiroshi_cache/v6_next/transfer_16. No simulator defaults changed.

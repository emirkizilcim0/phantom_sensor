# Transfer 20 • Ambiguous directions and large misses

[Independent review and timing audit](REVIEW.md) covers the stationary replay, early-radio comparison and endpoint matching limitation.

**Decision.** Keep Transfer 19 as the research comparator. Transfer 20 missed the accuracy safeguards. The validation-constrained fallback had a smaller effect than required. The Pygame defaults and installed models remain unchanged.

![Transfer 20 trade-off](tradeoff.png)

## Unseen-building test

Each of 32 newly generated procedural buildings supplied four pairs of walks, 256 walks total. In each pair the final bearings differ by at least 90° and both transmitter and final receiver distances differ by at most 0.50 m. Median absolute gaps were 0.28 m and 0.32 m respectively. This is a selected challenge set. The numbers do not estimate average performance in arbitrary buildings. Matching only applies to endpoints. Earlier ranges, walking paths and wall interactions can differ.

| L route | First within 2 m | Any of three within 2 m | Any clear hit | Median m | P90 m | Over 6 m |
|---|---:|---:|---:|---:|---:|---:|
| T14 map only | 23.8% | 58.2% | 49.6% | 5.04 | 8.06 | 39.5% |
| T19 | 33.6% | 66.4% | 57.0% | 5.22 | 7.73 | 39.5% |
| T20 | 18.0% | 46.1% | 39.5% | 4.31 | 6.84 | 21.9% |
| Secondary fallback | 32.8% | 65.6% | 56.3% | 5.16 | 7.65 | 37.5% |

The primary change in P90 was −0.89 m [−1.33, −0.55], with 45 fewer misses over 6 m. First hits fell by 15.6 percentage points [−21.9, −9.8], any-three by 20.3 [−28.5, −12.9] and clear hits by 17.6 [−27.0, −8.6]. Each loss exceeded the two-point tolerance. A clear hit needs a center within 2 m with over 30 cm obstacle clearance. A center is not a verified search polygon.

T20 preferred nearer locations. The median predicted radius dropped from 3.91 m to 2.72 m while the true median was 4.13 m. Shuffling the three Wi-Fi observations to another walk in the building changed first hits by only 0.4 points [−4.7, 5.1] and P90 by −0.03 m [−0.36, 0.27] for intact minus shuffled. The three-region benefit was 3.9 points [0.4, 7.4] but disappeared with matched-partner swaps. The reduced tail appears largely explained by conservative positioning.

The optional fallback was specified separately after validation and before test scoring. It replaces a T19 pick only above a validation-selected T20 overshoot threshold. It changed 8 first picks, saved 5 large misses, and lost 2 first hits. P90 changed by −0.08 m [−0.42, 0.00]. The total gain remains uncertain.

## Does moving help?

| Route | T19 first | T20 first | T20 any three | Bearing head paired assignment (95% interval) |
|---|---:|---:|---:|---:|
| L | 33.6% | 18.0% | 46.1% | 51.6% [40.6, 62.5] |
| Straight | 34.4% | 22.7% | 49.6% | 57.0% [47.7, 66.4] |
| Stationary | 30.5% | 16.0% | 44.1% | 50.8% [39.1, 62.5] |

The diagnostic supplies the two true directions at scoring time and awards ties half credit. None reliably exceeds chance. T20 open-search first bearings on L were within 45° on 35.5% of walks. Straight and L share their last two stops. The first stop changes both LiDAR and Wi-Fi. The experiment cannot attribute route differences exclusively to Wi-Fi. Earlier experts were developed mainly on L routes.

An exploratory replay after scoring reproduced the original first picks exactly. T19 first-hit gain over a different walk in the same building was 5.5 points [2.3, 8.6]. Against the matched partner it was 5.1 [0.8, 9.0]. Swapping only the two earlier listens cost 1.2 [−1.2, 3.9]. This supports a small contribution from Wi-Fi to the T19 first guess. It does not establish that movement resolves ambiguous directions. In the raw simulator 47 of 256 final windows were constant before noise. T20 missed by over 6 m on 23.4% of those and 21.5% of the other 209. Flat windows alone cannot explain the errors.

## Protocol and reproducibility

One never-seen walker, one transmitter, one mobile receiver. Independent trajectories generated backwards from paired endpoints. Each walk replayed with identical timing at three stops, 4 seconds each, 100 Hz amplitude. A 20.25 s schedule includes two 1 m legs at 0.4 m/s on mobile routes. The straight route waits during the L turn. No prior plan or empty observation enters inference. The Pygame worker uses the empty channel for simulator noise scaling. The final listen, noise draws and final processed features are matched across routes. Visibility checks at 5.5 Hz and sampled obstacle checks passed. Seeds, building and window fingerprints were disjoint from earlier split manifests. No hardware or presence evaluation. The worker retains its existing simplified body and multipath limitations.

The joint head retrained on 1,312 prior development walks in 164 buildings with the frozen T19 bearing model without pair loss and dedicated range model. Three seeds, 400 steps each. A learned overshoot output supervises distance beyond 5 m. Twelve additional matched validation buildings determined checkpoints and ranking on the L route. Test buildings were generated after locking. Intervals use 5,000 paired building bootstrap draws. Secondary intervals are individual and unadjusted for multiple comparisons.

From the repository root run python -B on simulation/v6next scripts in this order in an isolated workspace with upstream checkpoints and development caches. Run t20_data.py val, t20_fit.py, t20_eval.py val, t20_data.py test, t20_eval.py test, t20_fallback.py test, t20_diagnostics.py, t20_replay.py and t20_plot.py. Run t20_fallback.py val before test evaluation. It was originally frozen during test rendering. See slam_out/v6_next/transfer_20 for plans, manifests, locks, choices, weights, reports and per-walk outputs. Large traces are under D:/kiroshi_cache/v6_next/transfer_20.

## Next question

Independently replicate the T19 matched-partner swap effect on fresh buildings with final-only versus early-only swaps. Evaluate a learned confidence model that flags ambiguous first picks while preserving the original three search regions. Measure the error and coverage trade-off without counting abstentions as hits.

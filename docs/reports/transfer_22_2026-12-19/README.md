# Transfer 22 • Receiver motion with equal LiDAR information

**Decision.** Moving along the L route did not improve the primary directional outcome. The preregistered 5-point target was above the paired interval's upper bound on this matched, simulated challenge. No model or route was promoted.

![Directional accuracy changes](direction.png)

## Main comparison

A shared direction model predicted a bearing using only the final scan, stopped Wi-Fi and measured poses. No possible directions were supplied for the main test. Both routes achieved 93 of 256 within 45°. The moving difference was 0.00 percentage points, 95% interval −4.69 to +4.69. This does not establish exact equivalence or rule out gains on other routes or hardware.

| Outcome | Moving | Stationary | Moving minus stationary, 95% interval |
|---|---:|---:|---:|
| T22 within 45° | 36.3% | 36.3% | 0.0 pp [−4.7, +4.7] |
| T22 more than 90° off | 35.5% | 40.2% | −4.7 pp [−10.2, −0.4] |
| T22 mean angular error | 76.5° | 77.1° | −0.6° [−6.1, +3.3] |
| Assignment given both candidate directions | 56.3% | 53.1% | +3.1 pp [−6.3, +12.5] |
| Frozen T19 bearing within 45° | 32.0% | 30.9% | +1.2 pp [−2.3, +5.1] |
| Frozen T19 first within 2 m | 28.1% | 26.2% | +2.0 pp [−2.3, +6.3] |
| Frozen T19 any of three within 2 m | 59.4% | 59.0% | +0.4 pp [−5.5, +5.9] |
| Frozen T19 median error | 4.68 m | 4.95 m | −0.27 m [−0.86, +0.07] |
| Frozen T19 P90 | 7.66 m | 8.01 m | −0.35 m [−0.76, +0.15] |
| Frozen T19 over 6 m | 80/256 | 93/256 | −5.1 pp [−10.2, −0.4] |

Intervals use 5,000 paired whole-building bootstrap draws. Secondary comparisons are exploratory with no multiplicity adjustment. The apparent reductions in extreme misses warrant replication. The T19 position model was trained with earlier LiDAR available and is evaluated here with that input masked. These scores are specific to this test.

## What the controls establish

- Replacing just the first two Wi-Fi observations with the opposite walk in the pair gave 37.9% within 45° on the L route. Intact minus swapped was −1.6 points [−7.8, +4.3]. The required positive effect failed. The difference of those swap effects between routes was −0.4 points [−8.6, +6.6].
- Pose inputs must reflect the actual stops. The route comparison includes this geometry. Early partner swaps retain the measured poses, maps and last listen. Even the >90° error reduction had no clear route-specific swap effect, −1.2 points [−7.0, +4.3].
- With early evidence zeroed and the pose history collapsed to the final position, all outputs were identical between routes. Within 45° was 34.4%. This is a diagnostic intervention. The model was trained for three listens.
- The assignment test uses both true directions at scoring time and awards ties half credit. It is unsuitable as a claim of autonomous localization.

## Timing and physical checks

The Pygame worker gained an opt-in packet schedule. Existing callers still get 50-packet segments. Each T22 listen has seven 50-packet segments, four 10-packet segments, nine packets and one terminal packet. All 400 indices are retained. The worker reports the actual placement index and uses a within-segment velocity estimate, with a backward difference at the last packet. All final placements now coincide with the labels, including sample 2024. Most packets still use segment-based propagation. This change does not establish real-world channel fidelity.

On a separate validation replay, the first 350 packets matched default rendering to relative error 1.40e−7. The final packet matched an independent endpoint trace to 2.02e−7. The audit checked 1,280 unique test windows, shared final recordings, receiver positions and all 6,400 paired times over the last 0.5 seconds. Maximum final-receiver and transmitter distance gaps were 0.49941 and 0.49904 m respectively. Minimum bearing separation was 90.18°. Earlier parts of the walk are unconstrained by the pair criteria.

## Design and limitations

One transmitter and one mobile receiver. Each of 32 fresh procedural buildings supplied four pairs of hidden walks. The 256 walks were each replayed on both routes, with identical person motion, transmitter, final observation and paired standardized noise. Each L leg is 1 m. Stationary waits through travel. Both listen for 4 s at each of three stops within 20.25 s. Full scheduled LiDAR visibility and sampled collision audits passed. Test seeds and building and window fingerprints were checked against prior split manifests. This selected challenge has a single walking person and does not measure presence, stationary people or arbitrary rooms.

Early scan features and clearance were zeroed, with uniform early location priors before radio trust estimation. Only a common final-stop scan was encoded. The frozen upstream networks retained their existing training. Three T22 bearing networks were trained on paired moving/stationary T12 and T14 training observations, 576 walks across 72 buildings. Checkpoint selection used 192 validation walks, including 32 new ones. The archived development traces use the older timing. All 32 fresh test buildings and four new validation buildings use the corrected schedule. The two early observations were exchanged only for control measurements. No floor plan, empty measurement or partner label entered inference. Simulator noise scale uses the worker's empty response internally.

## Reproduction

Use an isolated workspace with earlier development caches and checkpoints. Run python -B on simulation/v6next scripts in order. Run t22_data.py val, t22_fit.py, t22_eval.py val, t22_data.py test, t22_audit.py, t22_smoke.py, t22_eval.py test and t22_plot.py. The plan, hash lock, weights, results, audits, manifests and per-walk predictions are in slam_out/v6_next/transfer_22. Large traces are under D:/kiroshi_cache/v6_next/transfer_22.

A useful follow-up would predeclare a single large-error outcome, train both routes with the corrected timing and final-only map, and repeat early swaps on ordinary held-out walks. Require a clear benefit over both stationary and swapped controls before attributing an improvement to early Wi-Fi.

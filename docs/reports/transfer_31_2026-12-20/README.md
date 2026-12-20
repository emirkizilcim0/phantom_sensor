# Transfer 31 | Detecting and correcting a wrong search funnel

**Decision — keep the current Pygame behavior.** On 288 walks in 36 unseen buildings, the learned policy rescued five original misses and introduced six. It never moved the first predicted point. The independent 18-building challenge passed the safety comparison but showed no advantage from the extra listen.

![Coverage differences and recovery of original misses](comparison.png)

## Primary results

All rows use the same walkers at 24.24 s, including those for which the model skips the fourth listen. Coverage means the true walker center lies within the single displayed sector. It does not measure presence detection. These experiments assume one hidden walker throughout.

| Decision | Ordinary, 288 walks | Range-matched, 144 walks |
|---|---:|---:|
| Keep original T26 sector | 180 (62.5%) | 69 (47.9%) |
| Correct with three listens | 178 (61.8%) | 71 (49.3%) |
| Correct with four listens | 180 (62.5%) | 71 (49.3%) |
| Learned listen decision | 179 (62.2%) | 71 (49.3%) |
| Equal-rate random, expectation | 61.9% | 49.3% |
| Learned actions, repeat third packets | 178 (61.8%) | 72 (50.0%) |
| Learned actions, swap fourth packets within building | 178 (61.8%) | 70 (48.6%) |

* The initial miss detector at 20.24 s scored AUC 0.544 (95% interval 0.421–0.666) and 0.533 (0.399–0.661). Mean predicted miss probabilities were 29.8% and 27.6%, versus observed 34.7% and 48.6%. Brier scores were 0.228 and 0.293. Five-bin calibration errors were 7.1 and 21.0 points. The ordinary result failed the 0.65 AUC and lower-bound rule.
* The policy requested 40/288 and 26/144 extra listens. Mean extra listening time was 0.56 and 0.72 s. Each selected walk cost four seconds. The experiment compares location forecasts at a common time, without crediting a robot for driving elsewhere if it skips.
* Ordinary coverage changed by −0.35 points (95% interval −2.08 to +1.39) versus keeping the original and +0.25 points (−0.21 to +1.02) versus random listening at the same expected rate. Both failed the planned tests. Matched coverage changed by +1.39 points (−1.39 to +4.86) versus the original and zero versus random. The matched gain also occurred when the fourth window was withheld.
* Ordinary and matched sectors changed on 45 and 15 walks. Mean area remained 31.95 and 34.68 m² respectively, with a per-walk area check. All selected changes retained point one. Median error remained 3.85 and 5.41 m. P90 remained 8.56 and 8.83 m. Errors above 6 m remained 94/288 and 65/144. First-point hits under 2 m stayed at 35.1% and 31.9%. First-point clearance above 0.30 m stayed at 76.7% and 84.0%. The primary point was always inside the displayed sector. Free floor under that prediction is still uncertain.
* Intervals use 5,000 paired resamples of entire buildings within each split. Random coverage is an analytic expectation conditional on the action rate, recomputed per resample. The matched challenge has only 18 independent units. A zero observed difference across bootstrap draws does not prove identical future performance.

## What limited the result

The following diagnostics use known labels after scoring. None chooses a deployed action.

1. **Most misses involved direction.** Of 108 ordinary misses at the final time, 79 were outside only the angle, 15 only the range and 14 both. The matched counts were 62, 9 and 4.
2. **The two suggested corrections were often too similar to the original.** Even with fresh radio, just 9 of 108 ordinary misses and 5 of 75 matched misses had any covering replacement among the two proposed sectors. An ideal selector limited to those ordinary replacements plus the original could add at most 9/288 (3.13 points). That falls short of the five-point goal for that set of options.
3. **Retaining point one is sometimes impossible.** A retrospective search over allowed widths, angle starts and anchored radial bounds found 34 ordinary misses and 12 matched misses where no sector could include both the predicted point and the walker at the original area. For 74 ordinary misses a feasible anchored solution existed. The search uses small tolerances at sector boundaries.
4. **The listen decision has little influence with this correction model.** Comparing always vs never on ordinary walks, three misses became hits and one hit was lost. A perfect decision between these two actions could cover just 181/288, one more than the original. On the challenge, one rescue and one harm were possible, both selected. The best possible choice there yields 72/144. These limits apply to this trained pair of actions only.
5. **The training trajectory extension differs from fresh walks.** The first three development windows were reused. New paths start at the old endpoint with a newly sampled heading. At 20.24 s, heading changes over 45° occurred on 340/512 training and 91/128 validation walks. Fresh ordinary paths run continuously in one-second segments, with no turn boundary at 20.24 s (0/288). The matched paths run backwards from constrained endpoints, placing a segment boundary at 20.24 s (75/144). This mismatch could affect learning. It does not establish why the policy failed. Median four-second displacement was 1.08 m ordinary and 1.34 m matched.

## Protocol and models

The [original plan](../../../slam_out/v6_next/transfer_31/PLAN.md) defines the ordinary primary tests and matched guard. Only development data were used for choices. Training involved 64 buildings, validation 16. The saved lock contains model and code hashes before fresh scoring. The 36 ordinary and 18 challenge buildings have equal representation of 12, 12.5 and 13 m square windows. Each contributes eight never-seen walking trajectories at 0.55–0.90 m/s. Matched pairs end at least 90° apart with ranges to both transmitter and receiver matched to 0.50 m over the last 50 samples. Results describe simulation only.

The simulated robot follows two perpendicular one-meter legs, one fixed transmitter and one mobile receiver. Each listen uses 400 amplitude packets over 4 s. Last packet times are 3.99, 10.99, 20.24 and 24.24 s. The fourth listen uses the third pose and unchanged LiDAR. The renderer uses the existing interactive channel, 200k rays and depth 5. The simulator uses background strength to set synthetic noise. No empty reference, true floor plan, walker position or geometry labels enter the decision models. The generator verifies visibility at scheduled scans and checks paths for collisions. File checks separately reconstruct packet alignment, final labels, split identities, clearance and baseline predictions.

* The miss predictor compared five small neural ensembles. Development selected calibration of the original posterior mass. Cross-fitted training risk estimates and building-held-out spatial predictions feed correction selection.
* A shared polar convolutional model predicts a distribution for each action. A decoder compares the incumbent against an anchored and an unrestricted sector at equal area. A switch penalty and estimated clearance and first-point quality constrain changes. A new first point is possible when the unrestricted option wins. None of the final policy actions selected this option.
* Four training folds supply paired rescue, harm and coverage labels for the listening network. The final correction uses four fits. The chosen listening ensemble uses six MLPs with three-listen context and a forecast for skipping. The threshold was chosen on validation and applied individually. The policy chooses before the optional feature is read. A separate replay then supplies both possible actions and the repeated and shuffled controls.
* The recorded development calibration was weak. There were just two rescue and eight harm examples when comparing always to never on the 512 training walks. Validation selected 32/128 extra listens. Two validation misses were rescued compared with skipping, but the policy covered 76 versus 78 for the unchanged original.

## Recommended next experiment

Generate continuous development walks with variable turn timing. Train a model to propose several directionally separated sector and point pairs internally. Keep one visible funnel. First measure how often any proposed pair covers an original miss on development buildings and compare that ceiling to the five-point improvement requirement. Then test ranking and clearance. Revisit the listening decision only after different observations yield enough distinct outcomes to train it. Reserve fresh buildings for evaluation.

## Files and reproduction

[Results and predictions](../../../slam_out/v6_next/transfer_31/) include the lock, development choices, model weights, predictions, metrics, per-walk CSV and diagnostics. The renderer cache lives under `D:/kiroshi_cache/v6_next/transfer_31`. The run relies on earlier T23 development records, T29 held-out predictions and the existing trained stack. An initial path error in the renderer save call was fixed before successful rendering. No earlier data, installed model or simulator default was replaced.

From the project root the original execution order was `t31_data.py`, `t31_features.py pre labels`, `t31_miss.py`, `t31_risk.py`, `t31_correct.py cross`, `t31_correct.py full`, `t31_policy.py`, then `t31_eval.py` with `lock`, `test` and `matched` separately. Use Python with `-B` and scripts under `simulation/v6next/`. Existing weights and score files are protected against overwrite. Use a clean copy for retraining.

To recheck the saved results without retraining, run the following from this report directory.

```powershell
python -B audit.py
python -B diagnose.py val test matched
python -B constraint.py
python -B plot.py
```

# V6 through-wall localization in familiar rooms

16 December 2026 · Simulation · One fixed transmitter and one mobile receiver

**The primary test failed.** For positions excluded from training, the CSI-only V6 regressor had 2.000 m median error, compared with 1.959 m from stop and transmitter geometry. The required improvement was 0.30 m. No model was promoted. This study does not measure accuracy in new buildings.

**The network did use the Wi-Fi signal.** Replacing it with CSI generated at another position in the same room raised median error from 2.000 to 2.501 m. The estimated penalty was 0.502 m, with an exploratory 95% interval of 0.146 to 0.739 m resampling seven source groups. Direction and magnitude both changed. That is a reason to keep investigating how to generalize position cues.

![Position and motion comparisons](familiar_positions.png)

## Primary comparison

L2 has eight held-out positions per room, 12 realizations each, 960 in total. Each trial contains a simulated person. Error is the Euclidean distance from the predicted route-frame coordinates to the nominal body centre. A smaller error is better. Presence and false alarms were outside this test.

| L2 model or control | Median (m) | P90 (m) | Within 1 m | Within 2 m |
|---|---:|---:|---:|---:|
| Geometry only | 1.959 | 4.222 | 15.0% | 52.5% |
| Causal LiDAR map only | 2.062 | 3.925 | 16.3% | 47.5% |
| Simple CSI CNN | 2.263 | 6.740 | 16.8% | 42.4% |
| V6 CSI encoder with regression head | 2.000 | 4.915 | 19.0% | 50.0% |
| V6 with another position's CSI | 2.501 | 5.685 | 11.8% | 34.8% |
| V6 with body response removed | 3.104 | 6.540 | 11.3% | 29.3% |
| CNN trained without body response | 2.594 | 7.150 | 16.0% | 35.6% |
| Room training mean, privileged | 2.223 | 4.214 | 16.3% | 42.5% |
| Global training mean | 3.097 | 6.146 | 11.3% | 31.2% |
| Map and geometry gate, exploratory | 2.146 | 3.925 | 18.8% | 46.3% |
| Map, geometry and V6 gate, exploratory | 1.962 | 4.491 | 19.4% | 51.4% |

The [protocol](PROTOCOL.md) and [split](split.json) were recorded before fitting. [Validation](selection.json) selected V6 over the simple CNN (1.973 vs 2.371 m) and geometry over the map (2.130 vs 2.133 m). The thresholds were applied to the unrounded scores.

| Required L2 condition | Finding | Decision |
|---|---|---|
| Median gain at least 0.30 m | −0.041 m | Fail |
| Lower limit of paired room interval above zero | −0.248 to +0.261 m | Fail |
| At least 60% of swaps move closer to the donor position | 63.4%, median prediction displacement 1.55 m | Pass |
| Beat the separately trained no-person CNN and the V6 body-off control | 2.000 m vs 2.594 and 3.104 m | Pass |

Each swap is a one-to-one shuffle within the same room and motion condition. The donor is at least 1 m away. We regenerate its response using the recipient's yaw, movement trajectory and receiver random draws. Donor movement means the new prediction is closer to the donor than the original prediction was. The distance to the true target is evaluated separately. The no-person CNN uses the simpler encoder, so the paired body-off and matched-swap results are particularly useful.

Bootstrap intervals use 4,000 paired draws of entire groups. The sensitivity interval using seven source groups was −0.268 to +0.233 m for the primary gain. V6 beat geometry in six rooms. Leaving one room out at a time changed the pooled gain to between −0.126 and +0.017 m. These intervals describe this training run. They do not capture variation across independent fits, splits or simulator models.

## When motion helped

| L2 condition, 320 trials each | V6 median | V6 within 1 m | Swaps toward donor | Fusion within 1 m |
|---|---:|---:|---:|---:|
| Breathing alone | 2.318 m | 13.8% | 59.4% | 14.4% |
| Breathing and sway | 1.908 m | 21.9% | 62.8% | 20.3% |
| Breathing and small shift or lean | 1.854 m | 21.3% | 68.1% | 23.4% |

Geometry alone gives 1.959 m and 15.0% in each row. The small-shift group shows a 0.105 m median advantage for V6, with a source-group interval of +0.009 to +0.383 m. Breathing alone gives a 0.359 m disadvantage. These subgroup comparisons are exploratory, with no multiplicity adjustment. Motion was limited to 6 cm and no walking was simulated.

**Fresh trials at known positions (L1).** With new yaw, motion and noise draws at the 160 training positions, V6 reached 1.664 m and 26.6% within 1 m. Geometry reached 1.960 m and 19.4%. The 0.296 m advantage shrank at held-out positions. The room interval was +0.033 to +0.529 m, and the source-group interval was −0.066 to +0.444 m. This pattern is consistent with learning aspects of familiar positions.

## Exploratory combination of predictions

The [follow-up plan](FOLLOWUP.md) was written after primary results. A small network learned weights for the map, geometry and V6 predictions. Each training position was assigned to one of four groups. The gate learned from predictions made by component models trained without that group. A matched two-input gate used only geometry and the map. Both used the original validation-selected components at evaluation. L2 is reused and the primary verdict stands.

Fusion reduced median error by 0.185 m relative to the two-input gate, with a source-group interval of −0.096 to +0.402 m. Against the stronger geometry-only baseline the gain was −0.003 m, interval −0.136 to +0.201 m. The within-1 m difference was +4.4 percentage points, interval −4.9 to +10.9 points. The gain over the two-input gate on that measure was only 0.6 points. P90 was worse than geometry. A reliable overall improvement has not been demonstrated.

## Methods and limits

- All ten rooms were previously used for GPU-B training. Five S3DIS rooms come from two areas, with five additional procedural buildings. All natural-data networks here started from fresh weights. Neither the old validation and test rooms nor sealed confirmation data contributed examples.
- The 320 cached positions were rechecked with a 32 cm horizontal envelope. Forty failed floor-grid clearance. No retained position was visible in the simulated LiDAR check at 5.5 Hz across 2,192 scheduled scans on the ten routes, with repeated poses deduplicated. The check covers the occupancy grid and sampled beams. It does not certify every 3D surface. To accommodate motion, the complete displacement trace was uniformly scaled whenever its peak exceeded 6 cm. One third of the evaluation traces were scaled.
- Of 280 eligible positions, 160 supplied 3,840 training trials, 40 supplied 480 validation trials, and 80 supplied 960 L2 trials. Six independent realizations of each training position supplied another 960 L1 trials. Orientation was sampled uniformly over the full circle. The 960 L2 trials represent 80 locations in ten rooms.
- The study used the first three 10 s listening stops on the route, a torso approximation, centre-stop illumination, at most 32 paths per link direction and the existing H4-PO body. The assumed 15–30 dB receiver SNR is unmeasured. H4-PO failed earlier plate agreement, smoothness and original cost gates. A spatial signature may be specific to this simulator or cached paths.
- Coordinates follow the existing route axes. The transverse axis is defined by the planner and its handedness varies by room. Of 80 L2 sites, 62 have positive transverse coordinates. This task does not establish two-sided search in an arbitrary room. Future transfer tests should use a fixed handedness based only on robot heading and report both signs.
- Simulated CSI went through the receiver model at 100 Hz, four-packet averaging and per-window AM1 normalization. The CSI-only models receive three ordered 250 × 52 amplitude arrays. They receive no map, room index, target list, timing metadata or empty reference. The simulator uses the static channel to synthesize observations. Only controls remove the person. The geometry baseline uses known stop and transmitter coordinates and end times. The map uses the robot's causal grid at stop three.
- The V6 encoder has a new coordinate regression head. Within-room relative displacement losses and an auxiliary training-position classifier supplement coordinate supervision. The classifier is unused for prediction. Each of the five models received 1,500 updates with identical batches of 48 and validation every 150 steps. There was one training seed and one position split. This is a diagnostic model separate from the previously tested V6Loc heatmap and installed robot.

## Separate artificial signal experiment

The earlier [two-dimensional control](../v6_next_learnability_2026-12-16/README.md) gave median errors of 0.155 m and 0.134 m on deliberately encoded coordinates. Here the reference tone and both coordinate signals were attenuated together. All levels used the same 384 fresh random coordinate labels, single-stop holdout backgrounds, phases, receiver noise draws and SNR. The background rooms were proc_44 and proc_47. Synthetic labels have no relationship to physical positions. No artificial cue entered the natural training, fusion or evaluation.

| Maximum coordinate depth (dB) | Median realized RMS (dB) | Original CNN median (m) | Original V6 median (m) | Mixed-strength CNN median (m) | Mixed CNN within 1 m |
|---|---:|---:|---:|---:|---:|
| −20 | −24.0 | 0.144 | 0.139 | 0.342 | 95.8% |
| −25 | −29.0 | 0.376 | 0.285 | 0.317 | 98.7% |
| −30 | −34.0 | 1.424 | 0.589 | 0.462 | 91.9% |
| −35 | −39.0 | 2.575 | 1.189 | 0.731 | 67.2% |
| −40 | −44.0 | 3.299 | 1.988 | 1.209 | 41.4% |
| −45 | −49.0 | 3.625 | 2.744 | 1.758 | 23.7% |
| Off | — | 3.773 | 3.924 | 4.069 | 3.4% |

The additional CNN was trained for 3,000 updates with levels randomized from −45 to −20 dB. It handled weak artificial signals better and gave up accuracy at the strongest level. Training schedules differed. The test provides a training hypothesis, without isolating the effect of augmentation or estimating the best possible threshold. The code uses two independent frequency patterns and a reference tone. Neither their structure nor their power should be assumed equivalent to a person's multipath response.

## Decision and reproduction

Keep the saved models for research. The next useful experiment is a **building-held-out test with a consistent robot coordinate frame**. Use the existing development cache, hold out whole source areas, balance both transverse signs and compare matched training schedules with and without randomized receiver conditions. Train a geometry baseline and compare it to the same network given CSI. Preserve the within-room swap, body-off and randomized-heading checks. Report P90, median, within 1 m and breathing separately. Use only measurements available to the robot. No new experiment has been launched.

The [GPU ledger](gpu.jsonl) records 77.3 seconds for natural models, 96.4 for out-of-fold predictions and 62.9 for the synthetic strength study. Total use was 236.6 of 900 seconds. There were no retries, new path extractions, hardware recordings, installed changes or sealed evaluations.

The CPU checks below run from the project root with the existing Python environment. They verify protocol and implementation hashes, split membership, prediction schedules, all five checkpoint selections, donor matching, out-of-fold assignments, saved gates, strength scores and budget. The verification script rebuilds the derived audit file. The figure script reads the results.

```powershell
python -B simulation/v6next/familiar_verify.py
python -B simulation/v6next/familiar_figure.py
```

For independent reproduction use a separate working copy with a fresh output directory in familiar_plan.py and the previous GPU-B and learnability caches available. Keep the protocol and follow-up documents with that run. The script order is familiar_plan, familiar_run, familiar_score, familiar_fusion, familiar_compare, familiar_strength, familiar_verify and familiar_figure, all under simulation/v6next. The GPU scripts refuse to replace existing training directories. The original run's [setup](setup.json), [scores](scores.json), [gate results](fusion_scores.json), [strength curve](strength_curve.json) and [audit](audit.json) are retained. The natural weights are in models, the gate weights in late and the synthetic model in strength.

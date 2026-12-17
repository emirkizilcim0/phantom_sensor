# E1 Stage 1 report (14 Dec 2026)

Design: `E1_design_frozen.md` (§1–8, amendments A1–A3, all written before any result was seen).
Raw results: `stage1_results/evaluation.json`. Post-hoc diagnostic: `stage1_diagnostics/side_signal.json`.
Nothing was installed. Stage 2, the perpendicular experiment and the sealed sets were not touched.

## 1. Frozen verdict: **FAIL**

Primary endpoint: along-route side, balanced accuracy over 252 complete matched pairs, 56 clusters, 5 cluster folds × 2 seeds.

| variant | balanced acc. | pair ordering |
|---|---|---|
| **main** | **0.508** | 0.512 |
| map_only | 0.500 | 0.004 (constant output) |
| geometry_only | 0.500 | 0.008 |
| csi_only | 0.486 | 0.472 |
| shuffled_csi (strongest control) | 0.510 | 0.548 |
| shuffled_pose | 0.492 | 0.488 |

- main − shuffled_csi = **−0.002**, 95 % cluster CI [−0.024, +0.020], half-width 0.022.
- §7 criteria: acc ≥ 0.60 ✗, improvement ≥ 0.05 ✗, CI lower > 0 ✗, half-width ≤ 0.10 ✓.
- The interval is narrow, so this is a **FAIL**, not INCONCLUSIVE. Any true gain over shuffled CSI above about 2 points is excluded.

Every split also gives FAIL, with main between 0.50 and 0.53 and no control-adjusted gain:

| split | pairs (clusters) | main | map_only | shuffled_csi |
|---|---|---|---|---|
| S3DIS | 80 (13) | 0.525 | 0.500 | 0.500 |
| procedural | 172 (43) | 0.500 | 0.500 | 0.515 |
| breathing (B) | 126 | 0.508 | 0.500 | 0.528 |
| breathing + shifts (L) | 126 | 0.508 | 0.500 | 0.492 |
| with approach | 52 (11) | 0.529 | 0.500 | 0.490 |
| without approach | 200 (46) | 0.502 | 0.500 | 0.515 |

**Pair-swap counterfactual (main).**
- Feeding each member's CSI with its partner's context changes the side output by a mean of 0.008 (median 0.005).
- 5.6 % of decisions flip.
- The "follows swapped CSI" rate of 1.00 is degenerate, as warned in A3. The two members' contexts are almost identical, so both members get the same output whatever the CSI. map_only shows the same 1.00 with zero change.

The side head barely moves. Test outputs have a standard deviation of 0.03 around 0.53. The spatial-claim checks do not apply.

## 2. Localization (secondary, descriptive)

540 occupied missions, 63 clusters. Argmax decoding:

| variant | median | P90 | ≤ 1 m | ≤ 2 m | along-route abs. error | perpendicular abs. error |
|---|---|---|---|---|---|---|
| main | 2.23 m | 6.30 m | 17 % | 41 % | 1.30 m | 1.08 m |
| map_only | 2.27 m | 6.39 m | 16 % | 39 % | 1.33 m | 1.19 m |
| shuffled_csi | 2.35 m | 6.08 m | 17 % | 38 % | 1.33 m | 1.12 m |
| shuffled_pose | 3.10 m | 6.85 m | 13 % | 29 % | 1.33 m | 1.84 m |

**Gains over the controls.**
- Main's median-error reduction is +0.04 m over map_only (CI −0.24 to +0.30) and +0.11 m over shuffled_csi (CI −0.16 to +0.35).
- With expectation decoding main is slightly *worse* than both controls (−0.14 m and −0.12 m; the CIs include 0).
- S3DIS and procedural behave the same.

**What the map does and doesn't give.**
- The localization ability comes from the map and robot pose. Shuffling the pose costs about 0.9 m, so the model uses room geometry to guess where people can be.
- The CSI adds nothing measurable.
- Along-route error (about 1.2–1.3 m) is the same for every variant, roughly what guessing the route centre gives.

## 3. Presence (secondary; validation-calibrated thresholds, A3)

Pooled: 540 occupied and 144 empty test missions.

| variant | test recall | actual test FA | AUC (descriptive) |
|---|---|---|---|
| main | 0.587 | 6.9 % | 0.83 |
| csi_only | **0.904** | 8.3 % | **0.95** |
| shuffled_csi | 0.833 | 17.4 % | 0.90 |
| shuffled_pose | 0.607 | 5.6 % | 0.86 |
| map_only | 0.081 | 8.3 % | 0.50 |

- Main's recall gain over map_only is +0.51 (CI 0.43–0.58). The calibrated FA lands near the nominal 5 % (6.9 %).
- S3DIS and procedural are consistent: main recalls 0.57 and 0.60; csi_only recalls 0.92 and 0.90.
- **This is presence, not localization.** Shuffled-CSI donors are occupancy-matched by design, so their CSI still says "someone is here", which explains the high shuffled_csi AUC. The 17 % FA shows that its validation threshold does not transfer.
- The CSI clearly carries *whether* a person is in the room, from their breathing and motion. It does not carry *which side* they are on.
- Adding the map branch lowers presence AUC from 0.95 to 0.83. The checkpoint is chosen on total validation loss, which the heatmap term dominates (about 7.5 of 8 nats), so the presence and side heads are not what model selection optimizes.

## 4. Post-hoc diagnostic: is the side in the signal?

This is a CPU physics diagnostic, allowed for diagnostics and written after the verdict. It is not a method and changes nothing.

Within each pair I compared the temporal amplitude variation at the two end stops, s1 and s3, using the log ratio A = log(E_s3 / E_s1):

| data | pairs where A(ahead) > A(behind) | median \|A gap\| between members |
|---|---|---|
| noiseless renders (100 Hz) | 0.496 | 1.05 (≈ 2.9×) |
| ESP32-impaired test draws (25 Hz) | 0.512 | 0.17 |

**Reading.**
- The two members of a pair do produce very different signals in the noiseless channel, so the person's position matters.
- But the difference has no consistent direction. In half the pairs the stop *farther* from the person sees more variation. Signal strength at a stop is set by room-specific multipath, not by distance.
- The ESP32 impairments then shrink the between-member difference about 6× in this feature.
- A model would have to learn a room-specific inversion from about 400 training missions in unseen rooms. With one Tx, one moving Rx and three stops 1.1 m apart, that is not learnable here.
- This matches the earlier Wi-Fi-only finding: one link can detect a never-seen person but cannot place them.

**Not verified:** training-set side accuracy was not saved, so I cannot rule out under-fitting of the side head. Its near-constant outputs and the null diagnostic both point to missing signal rather than a learning failure, but that is an inference.

## 5. Execution and budget

**Render**
- 684/684 missions at the locked settings (E, centre-line, depth 10, 1M rays, 10-packet segments).
- The first attempt crashed with a Dr.Jit `CUDA_ERROR_LAUNCH_FAILED` after 416 missions, at 3.54 h.
- The resume script (`scripts/csi_fix/e1_stage1_resume.sh`) rendered only the missing 268, in 2.04 h, with no further faults.
- `--verify` passed, and features covered 684/684.

**GPU time**
- Render 5.59 h + training 0.30 h = **5.89 h of the 7.7 h approved**.
- All 6 variants × 5 folds × 2 seeds completed, so no seed was dropped.

**Caveats**
- The heatmap dominates checkpoint selection.
- About 29 validation empties per fold make each calibrated threshold coarse.
- 200 of 252 pairs have no approach leg; with-approach results come from only 11 clusters.
- The simulated person is a wood box, which earlier work showed to be weakly scattering.
- Everything here is simulation only.

## 6. Stopped here

As instructed, I have not started Stage 2, the perpendicular experiment, any retraining, installation or sealed evaluation. The decision on what follows is yours.

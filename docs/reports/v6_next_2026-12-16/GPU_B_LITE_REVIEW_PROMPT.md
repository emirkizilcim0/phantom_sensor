# Claude Opus 5.5 — Finish GPU-B-lite and diagnose unseen-room localization

Work in the existing kiroshi_optics checkout. Read the current files first. Preserve all active processes, caches, checkpoints, experiment histories and the original acceptance criteria. Keep chat output short. Put the detailed evidence, reproducible commands and next experiment design in the project reports.

## Objective and limits

Determine whether Wi-Fi helps a learned model locate a never-seen person behind a wall in an unfamiliar simulated building, especially when they move. Our semester deliverable is simulation. Use one mobile robot, one single-antenna receiver, one transmitter, causal LiDAR and odometry, no prior floor plan, no empty-room reference and no prior sighting of the person. State how the robot obtains the transmitter pose. Disclose any simulation-only pose assumption.

Use learned inference. Keep physical calculations in simulation and diagnostic evaluation. Use ground-truth simulation labels for learning. No analytical localization teacher, fixed physics layer, privileged test-room template, candidate position list, target-dependent map or hand-coded spatial decision rule at inference. Keep proposed losses and ordinary preprocessing separate from deployed localization logic.

Complete only the already approved GPU-B-lite jobs, checkpoint re-selection and reporting within **6,600 cumulative GPU seconds**, including retries and evaluation. CPU analysis of existing artifacts is welcome. Do not launch new training campaigns, replacement controls, new rendering, hardware work, production training, installation, sealed confirmation tests or commits. Design follow-up experiments for review. Never spend GPU time twice on work already complete.

## 1. Recover the current state before taking action

Read these files under `slam_out/v6_next/` first.

- `GPU_B_LITE_AMENDMENT.md` including R2, R3 and the follow-up, `GPU_B_LEDGER.jsonl`, and `.gpu_b_heartbeat.json`.
- `04_dataset_design/gpub_frozen.json`, `04_dataset_design/gpub_all_rooms.json`, `gpub/extract_progress.json`, `gpub/train_run.log`, `gpub/runs_done.json`, `gpub/test_rows.json` and `gpub/planted_agc_check.json`.
- Any `gpub/reselection.json`, `gpub/pred_*_reselected.npz`, `gpub/report.json` and final decision reports already written.
- `GPU_A_PILOT_FROZEN.md`, `GPU_A_VALIDATION_RESULTS.md`, `gpua/orientation_study.json` and `V6_DECISION_POINT_1.md` for the scope of earlier claims.

Inspect `simulation/v6next/gpub_train.py`, `gpub_reselect.py`, `gpub_report.py`, `gpub_lib.py`, `gpub_maps.py`, `model_v6.py` and the actual preprocessing function `simulation/robot_testing/e20_lab.py::dyn`.

Check whether another process or wrapper already owns training, re-selection or reporting. Do not interrupt, duplicate or race it. If training is active, let it finish. If the approved R3 step is pending and no process owns it, run `python simulation/v6next/gpub_reselect.py` once after training, inside the remaining ledger allowance. If partial results exist, verify their provenance and resume only missing work safely. Avoid overwrites. Then run `python simulation/v6next/gpub_report.py` once the required predictions have passed completeness checks. If results already exist, audit them. If blocked by budget, preserve partial outputs, label affected conclusions incomplete and report the exact remaining work.

## 2. Verify R3 before interpreting test results

- The active split has 10 training rooms with 320 positions, 6 validation rooms with 188 positions and 6 test rooms with 190 positions. Verify the actual names against the run log. Check building and geometry overlap, procedural lineage, exclusion of GPU-A pilot rooms from test, three-stop versus five-stop availability, and full-rate never-seen and clearance audits. Report any discrepancy.
- Expect 376 balanced validation samples, 94 per motion, using every second position in each validation room. One room has 28 positions. Verify the same rows, order, batch boundaries, draws, SNR, motion and orientation for CSI on versus off. The synthesis code seeds at batch level. Record enough information to reproduce it.
- Select by corrected validation median only. Allow steps 0, 180, 450, 900, 1350, 1800 and the saved in-run best. Log the actual step inside each chosen checkpoint. Exclude timing-run checkpoints. Verify all six required runs completed, including positive, full, map-only, no-person, shuffled-CSI and randomized-label. A missing control must never default to a pass. Treat CSI-only as optional.
- Compute the training-mean prior from the actual 10 training rooms only. Its median error on the same validation positions should be about 2.954 m. Select the stronger deployable baseline using validation alone. Use identical test targets, row IDs and room order across models. Expect 1,520 paired test rows, 380 per motion, in four independent building groups. Verify the counts.
- Use only R3 re-selected predictions for the official report. Keep the earlier predictions from breathing-only checkpoint selection unopened and excluded. Avoid tuning, rescoring alternative variants or choosing thresholds using the test set. Preserve original criteria and distinguish new exploratory analyses.

## 3. Answer the spatial question directly

Lead with whether natural CSI improved localization on unseen buildings relative to the chosen baseline, and separately relative to map-only. Report overall and by motion. B means breathing, BS means breathing with sway, L means small shifts and leaning, S means stationary. **There are no walking trajectories in this experiment.** Report BS and L individually before an optional pooled movement summary.

For each group, show sample count, median, mean, P90, within 0.5, 1, 2 and 3 m, over 5 m, along-route and perpendicular median absolute errors, and zone accuracy. Show full, map-only, prior, no-person, shuffled and randomized-label results side by side. Explain that the current zones are 2.4 m grid bins. Include changes in metres and percentage points, the number of rooms improved, and any trade-off in large errors. Break results down by room, building, S3DIS versus procedural, route design, seen versus held-out yaw sectors, and SNR. Flag confounding where a design occurs only in some rooms.

Use G = median error of validation-selected baseline minus median error of full V6Loc. Resample matched building groups for paired 95% intervals, and report leave-one-building-out sensitivity. There are very few independent groups. Do not treat repeated trials as independent buildings. Retain the original pass conditions including G ≥ 0.30 m, CI lower bound above zero, ≥ 60% of swaps toward the donor, no-person control not explaining the gain, and planted validation median below 1 m. Give each gate a separate outcome. Report a failed control as a limitation on the interpretation. A training failure does not establish a physical impossibility.

For the matched swaps, verify donors are different positions at least 1 m away in the same room. Keep route, map, motion, yaw and impairments fixed. Report fraction closer to donor, median prediction displacement, displacement relative to donor separation, and accuracy loss after swaps. Compare against a matched null. Do not assume 50% is an exact null for every geometry. Separate the no-person training control from feeding no-person CSI to the trained full model. Verify which models receive shuffled data at training versus evaluation.

## 4. Explain the failures using evidence

Codex previously ran an independent CPU check on the saved step-300 checkpoints using the 376 validation examples. This is context only. CPU draws may differ from GPU draws. Do not select a model to match these numbers.

| Motion | Full median | Map-only median | Within 1 m full / map | Toward donor |
|---|---:|---:|---:|---:|
| Breathing | 2.291 m | 2.400 m | 11.7% / 9.6% | 50.0% |
| Breathing plus sway | 2.237 m | 2.400 m | 11.7% / 9.6% | 53.2% |
| Mild movement | 2.290 m | 2.400 m | 13.8% / 9.6% | 52.1% |
| Stationary | 2.495 m | 2.400 m | 8.5% / 9.6% | 43.6% |
| Overall | 2.315 m | 2.400 m | 11.4% / 9.6% | 49.7% |

Mild-movement median error was 2.294 m with swapped CSI. Median predicted displacement was 0.115 m. Across all motions the model improved in three of six validation rooms. One room, proc_30, improved by about 1.16 m. Check whether a few rooms dominate. Separate directly observed results, likely explanations and unresolved questions.

1. **Location bias and map dependence.** About 79% of training positions and 93% of all validation positions have positive route-frame y. Reproduce this by room. Determine how the positive axis was chosen and whether it requires unavailable geometry. Audit which features the robot could know, including route selection, hidden-side sign and transmitter coordinates. Check where map-only, no-person and randomized labels explain performance. Inspect prediction variation across positions within the same room.
2. **Training diversity and overfitting.** Each 1,800-step run with batch size 24 makes 43,200 draws from 320 fixed positions. Changing noise or yaw does not create new buildings. Compare training curves, validation error by checkpoint, confidence, entropy, spatial spread and gradient norms. Separate same-room repeats, new positions and new buildings. Do not infer unseen-position generalization from fresh noise at known locations. Explain any early optimum and whether longer training helped.
3. **Positive-control validity.** The existing cue varies two subcarrier halves at the same temporal frequency. The saved gain-control check shows strong recovery of x minus y but weaker individual axes. Determine whether two independent coordinates survive each processing stage. Use existing diagnostics and validation only. Check AGC, quantization, packet averaging, AM1 normalization and the encoder. Report error for x, y, x plus y and x minus y where data permit. Distinguish cue design, failure to learn and missing natural information. Do not assume AGC is the sole cause. A failed planted control weakens any conclusion about sensing limits.
4. **Orientation and body model.** GPU-A fixed-yaw identification used same-room templates. Random yaw reduced breathing results from about 56% to 31% within 1 m. Verify per-sample yaw independence, held-out sectors, pose and motion clearance. Audit whether the training path cap and pruning preserve spatial differences seen in GPU-A. Body H4-PO remains exploratory with G1 and G4 failures. The 15–30 dB SNR range is assumed. Do not boost body gain or select an easier SNR to improve scores.
5. **Prediction decoding and uncertainty.** V6Loc averages positions across heatmap cells. If separated peaks exist, this can place the point estimate between modes. Use available validation evidence to distinguish poor spatial evidence from poor decoding. Report what can actually be recovered from saved outputs. Entropy and zone IDs alone cannot reconstruct the heatmap. Do not use the test set to choose a new decoder. Show confidence versus observed error and coverage if available.

### Two implementation checks before making claims

- I checked the route axes for the current development split. Six of ten training frames have determinant −1, while all six validation frames have determinant +1. The planner uses the sign of the planned hidden-side normal. The synthesis path adds the angle of the travel axis to the sampled yaw. Check whether yaw sectors are defined relative to physical travel heading or signed route coordinates. A reflected frame changes the latter convention. Verify sector membership from the actual world-facing vector, report both conventions if they differ, and trace the source of the sign. This is a possible distribution mismatch, not proof of label leakage. Keep the frozen run unchanged.
- The original report code allows the no-person check to pass if that model's prediction file is missing. Verify all required control files are present before declaring any pass. Count the number of positions, orientations and motion draws per room, including missing values and ties. Reconcile the actual saved states and model IDs with the report.

The optional `csionly` run started after the six required runs. Let it finish within its existing allowance. Check its effective inputs. In the current trainer `use_map=False` removes the LiDAR features, while stop and Tx geometry still enter the model. If verified, label this result **CSI plus geometry, no LiDAR**. Report it beside full and map-only for each motion. Do not interpret its score alone as an isolated causal effect of Wi-Fi.

## 5. Recommend the smallest informative follow-up

Design only. Do not launch it. Choose one first experiment based on the corrected evidence. Give the minimal comparison, required data, independent split, acceptance and stopping criteria, GPU time, storage, code changes and consequences of each outcome. Address these possibilities and rank them.

- If the positive control fails, first design an isolated validation-only cue with two independently identifiable patterns that survive AGC. Check clean, impaired and post-preprocessing recoverability, map-only and CSI-only controls, generalization to new positions and avoidance of room shortcuts. Keep cue synthesis exclusively in the diagnostic. Never call a planted-cue gain natural localization.
- If the cue succeeds but natural swaps fail, compare map-first fusion with CSI-first spatial learning on the same training positions. Consider matched within-room examples at different positions with identical geometry, nuisance variation across repeated observations and training on simulator ground truth. Preserve orientation robustness and randomize irrelevant scene cues. Explain why the proposed objective would reward spatial evidence without encouraging room memorization. Do not use a mathematical teacher.
- If the signal transfers in some rooms only, prioritize more independent layouts and routes over repeated draws of existing positions. Reserve genuinely new development buildings for confirmation. Avoid reusing the current test rooms as a fresh test set.
- If the heatmap is informative but point accuracy is weak, propose a learned multimodal or coarse-zone output. Test against map-only and shuffled CSI at matched coverage. Keep continuous 2-D localization as a separate objective.
- If mild motion helps, design a distinct walking study with continuous trajectories, synchronized labels, cross-stop travel time, robot clearance, every-scan occlusion and no last-seen history. Define whether the target is current location at the end of the last listen or a trajectory. Keep walking claims out of the present study.

## Deliverables and stop

Save the corrected decision report, motion table, control audit, limitations and next-experiment proposal under `slam_out/v6_next/`. Link them from the existing reports index without overwriting previous research. Record seeds, code and checkpoint identities, budget, versions, split and reproduction commands. State any missing measurements. In chat give a concise verdict, the moving-person numbers, the strongest evidence explaining the outcome, and one recommended next move. Stop for review.

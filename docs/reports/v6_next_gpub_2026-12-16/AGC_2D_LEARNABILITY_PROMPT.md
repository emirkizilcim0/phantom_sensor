# Claude Opus 5.5 — Can the V6 training pipeline learn two independent coordinates from CSI?

I approve **one diagnostic learnability experiment only**, with a hard cap of **600 additional GPU seconds total**. Work in the existing kiroshi_optics checkout. Preserve GPU-B-lite and do not restart it. Proceed through the approved CPU checks, bounded GPU diagnostic and report without requesting routine confirmations. Stop at the decision point. Keep chat concise and put detailed findings in the project reports.

## 1. The question

Can a learned model recover two independently encoded, continuous coordinates from CSI after the complete simulated ESP32 receiver chain and production-style preprocessing, on fresh synthetic examples? If it cannot, locate the first failing stage. If it can, determine whether the existing V6 CSI encoder can do it too, within budget.

This is a deliberately artificial positive control. A pass demonstrates learning capacity for this cue. It cannot establish natural through-wall localization, hardware performance or cross-building transfer. A failure is evidence about this experiment only. Do not train repeatedly until something passes.

The capstone goal remains learned localization of never-seen people in unfamiliar simulated environments. Keep one transmitter, one mobile single-antenna receiver, no prior floor plan, no empty-room reference, causal observations and learned inference. Handwritten signal generation and statistics are confined to simulation and diagnostics. No mathematical teacher, analytical decoder, subcarrier ratio layer, hard-coded coordinate readout, hand-selected frequency extractor or privileged estimator in the learned inference path. Use synthetic ground-truth labels for training. Do not change the installed robot pipeline.

## 2. Establish the record on CPU

Read the final GPU-B-lite report, R1–R3 amendments, `gpub/report.json`, `gpub/reselection.json`, `gpub/planted_agc_check.json` and `GPU_B_LEDGER.jsonl` under `slam_out/v6_next/`. Inspect `simulation/v6next/gpub_lib.py`, `gpub_train.py`, `gpub_reselect.py`, `model_v6.py`, `gpu_budget.py` and `simulation/robot_testing/e20_lab.py::dyn`. Do not rerun old experiments. Never open the superseded non-reselected prediction files.

Write a dated erratum linked to the old report. Verify these discrepancies from the frozen manifest and saved R3 summaries without changing the original artifacts.

- There were **1,520 paired test examples** across six rooms in four building groups. dev_15 has 30 positions, the other five test rooms have 32 each. That gives 190 positions × four motions × two draws and 380 samples per motion. The 28-position dev_20 belongs to validation. R3 balanced validation has 376 samples.
- The selected planted control had median validation error **2.262 m with CSI and 2.359 m with CSI removed**. Its x minus y error was 2.251 versus 2.255 m. These are separate quantities. It failed the original sub-metre criterion. Correlation with x minus y does not by itself prove that all other information vanished.
- Full V6 median test error was 2.535 m versus 2.416 m for map-only. Median CSI-swap displacement was 0.023 m and 51.2% moved toward the donor. Mild movement gave 2.362 versus 2.416 m, but within 1 m was 8.42% versus 10.00%. This was shifting and leaning around a position, not walking. The observed full-model regression is a result. The underlying cause and natural identifiability remain unresolved.
- The old `csionly` option disabled LiDAR, while geometry and timing could still enter. This diagnostic must exclude all such information.

Use no GPU-B test building, validation room, pilot template or sealed data to develop this experiment. Use existing training-room channels or independent synthetic nuisance channels only. Historical aggregate results above are context. No re-selection or tuning against earlier test data.

## 3. Freeze a short protocol before any new result

Create a new directory, for example `slam_out/v6_next/learnability_2d/`, and an indexed report folder under `docs/reports/`. Use a unique suffix if needed. Save a dated plan with code/config hashes, commit and dirty state, random seeds, dataset partitions, encoding, amplitudes, models, loss, step ceilings, learning-rate schedule, checkpoint policy, pass rules, controls and budget. Log deviations with timing and reasons. Preserve unsuccessful attempts. Do not change the target threshold after seeing results.

- Use balanced continuous x and y drawn independently over a broad square inside the V6 output grid, for example −5 to +5 m on each axis. Cover all quadrants. Treat these coordinates strictly as synthetic labels, independent of real target location, channel, stop, room, route, sample order, yaw and SNR. Never use physical target coordinates to select a nuisance channel in this control.
- Make disjoint training, validation and final diagnostic holdout sets, with disjoint background groups where possible. Use separate random streams for label, background, motion, yaw, receiver impairment and cue phase. Fresh draws on training steps. Freeze evaluation samples and preserve row IDs, seeds, batching and labels. Reserve at least one independent group for the final diagnostic. Report group counts and avoid treating repeated trials as independent rooms.
- Keep the primary observation length and packet processing aligned with V6. A single 10-second observation suffices for the simplest test. Use the same shape for both learned comparisons. If using several stops, use a fixed count and prevent stop availability from revealing labels.

## 4. Make a genuinely two-dimensional cue

Reproduce the old single-wave, two-half cue as a CPU reference. Then create one predeclared replacement cue. For example, interleave four equal groups across the 52 subcarriers. Apply a balanced positive/negative modulation to the first pair of groups for x and a second balanced modulation to the other pair for y. Use distinguishable temporal patterns or rates. Encode each coordinate monotonically in a separate bounded positive modulation depth, so randomizing phase cannot make a positive and negative coordinate interchangeable. Keep channel magnitudes finite and avoid saturation. Keep the mean modulation across groups neutral. Document the exact encoding and why two independent differences should remain after a common gain change.

Inject the cue into complex CSI **before** receiver noise, per-packet phase, AGC, quantization, packet loss and normal preprocessing. Verify the actual operation order in code. Preserve the original receiver implementation, 100 Hz packet stream, four-packet averaging to 25 Hz and AM1 input normalization. Do not add a clean copy of the cue later in the pipeline. Do not expose the carrier waveform, labels, metadata or per-sample normalization constants as model features.

Use one deliberately easy, bounded two-axis strength as the primary plumbing check. Include the old strength range as a separate matched diagnostic if affordable. State relative power and peak depth. Never present an exaggerated cue as a physically realistic human response. No selecting the best strength or SNR on the final holdout. Use the existing 15–30 dB SNR assumption on the primary receiver test. Clearly mark it as unmeasured.

## 5. CPU preflight and stop conditions

Before spending GPU time, test both cues on training-side examples. Use paired nuisance draws when comparing configurations. Track clean CSI, noise, AGC, full ESP32, packet averaging and AM1. Report formula-free learned probe performance separately from any analytical diagnostic.

1. Hold y and the nuisance draw fixed, vary x, then reverse. Also compare pairs with identical x minus y but different x plus y. Measure whether the processed inputs distinguish them. Check for clipping, constant rows, NaNs, tiny denominators and label-order leakage.
2. Measure response to x and y separately. Examine both singular values of the two-axis response to small coordinate perturbations with matched nuisance draws, or an equivalent rank diagnostic. Also use sufficiently separated coordinate pairs to avoid quantization masking small changes. Correlation of a single signal with x minus y is insufficient.
3. Check whether a small learned CPU probe can recover each independent axis from processed CSI on held-out training-side draws. Compare against zero cue and shuffled labels. If using known carrier patterns for an offline sanity check, label that result privileged. Never pass those diagnostics to the learned network.
4. Verify that changing only the synthetic coordinate label has no effect with injection disabled. Verify identical model inputs for matched controls except for the intended intervention. No trainable model may read x, y, position index, candidate list, map, Tx/Rx poses, timestamps, route, room or seed.
5. Test that the CSI encoder and regression head receive finite nonzero gradients and can reduce loss on a tiny fixed batch. Distinguish this wiring test from generalization.

If the replacement cue collapses to one dimension, labels leak, or the input is invalid, stop before GPU training. Document the first broken step and the smallest repair. A CPU probe alone cannot establish a sensing limit. Clearly mark any inconclusive preflight.

## 6. Bounded training

Count all GPU allocation, timing, warm-up, tuning, retries, training and evaluation in one new ledger with a hard 600-second cumulative watchdog. Do not reset or mutate the previous GPU-B ledger. Make the limit independent of imported GPU-A or GPU-B globals. Check the effective cap after imports. Account for crashes. Reserve evaluation time before starting each run. Report observed throughput and actual seconds used. No automatic use of the remaining old budget.

Prioritize these two models in order. Fit the first one and its controls before spending time on the second.

1. A small learned temporal CSI encoder and direct two-coordinate regression head. No LiDAR, pose, geometry, location priors, modality dropout, auxiliary objectives, heatmap or confidence losses. Input is processed CSI alone.
2. The existing V6 CSI encoder with the same simple regression head. Give every sample the same constant geometry embedding if the encoder signature requires it. Disable modality dropout. Keep the training samples, control definitions and evaluation protocol matched. Verify the gradient path into the encoder.

Suggested allocation is 30 seconds for measurement, up to 210 seconds per model, 120 seconds for evaluation and 30 seconds of reserve. Adapt to measured throughput before seeing performance. If time is tight, complete model 1 properly and label model 2 pending. Use a second seed only if budget remains after required controls. Save initialization, regular checkpoints, best validation checkpoint, final checkpoint, optimizer state, curves, seeds and per-sample predictions. Choose checkpoints by validation median 2-D error. Evaluate the fresh holdout once with the frozen selection. Do not start a third model or a new search.

## 7. Required controls and decision

Use the same backgrounds, motion, noise and samples for each counterfactual. Run the controls on the selected model without optimizing against them.

- Remove injection and independently shuffle CSI across labels. Include a training-mean predictor. If feasible include an independently shuffled-label training sanity check. Distinguish shuffling at inference from retraining.
- Swap only x, then only y, using well-separated donor coordinates. Preserve the other coordinate and nuisance realization. Report movement toward the new target, signed change, cross-axis movement and median displacement. Also test changing both axes. Compare to a null with injection off and report ties.
- Report median, mean, P90, within 0.5, 1 and 2 m, x and y absolute errors, x plus y and x minus y errors, each coordinate's held-out association with truth, and performance by SNR and background group. Report paired uncertainty where group counts permit. Include the same-difference test. Check failures in each quadrant.

Use the original strict **median below 1 m** requirement on the primary full-impairment diagnostic holdout. For this new control also require evidence that **both** coordinates are learned. Before running, freeze quantitative per-axis and negative-control checks. Suggested thresholds are median absolute error below 0.75 m on each axis, at least 80% of one-axis swaps moving the correct way for changes of 2 m or more, median unintended-axis movement smaller than intended movement, and at least a 50% reduction in median 2-D error relative to the strongest of the mean, injection-off and shuffled-input controls. Label these additional rules as new. Preserve prior GPU-B conclusions. Treat missing required evidence as incomplete. Never call a one-axis shortcut, tiny-batch fit or clean-only result a pass.

## 8. Interpret the result and stop

Give one verdict for the simple model and one for the V6 encoder. Distinguish these outcomes.

- Cue fails before the network. Identify the first destructive operation. Do not blame natural Wi-Fi.
- Both models fail despite independently recoverable features. Prioritize input scaling, target units, optimizer, gradient flow and loss reduction. Establish whether fixed-batch fitting worked.
- Simple model passes and V6 fails. Propose a matched encoder ablation, including temporal pooling, covariance compression, normalization and conditioning. Do not request more rooms yet.
- Both pass. The positive control works. Propose the next **separately approved** experiment using natural CSI in familiar training rooms with randomized orientation. Separate fresh trials at known positions from entirely held-out positions. Compare CSI-only, geometry-only, map-only, matched within-room swaps and a no-person control. Include randomized orientation, per-motion breakdowns and room-level uncertainty. Test CSI-first pretraining and delayed fusion only if evidence justifies them. New buildings come later.
- If only the deliberately easy cue passes, explicitly state that weaker cues remain unverified.

Do not launch the next natural-data experiment. Do not propose real hardware collection this semester. Keep walking separate from small movements. Explain which result would justify the next GPU spend.

Save the protocol, erratum, controls, results, limitations, GPU ledger, exact reproduction commands and a short decision report. Link them from the reports index. Give me a short chat answer with the two model verdicts, median and P90, within 1 m, per-axis and swap evidence, strongest negative control, GPU seconds and one next recommendation. Stop for my review.

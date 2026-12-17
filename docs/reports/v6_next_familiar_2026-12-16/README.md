# Can Wi-Fi locate a person at a new position in a familiar room?

**V6 experiment 01 · 16 December 2026 · Simulation only**

Correct Wi-Fi observations reduced median localization error by 0.50 m relative to observations swapped between two hidden positions in the same room. The trained CSI encoder still missed the main target. At 80 new positions in ten familiar rooms, median error was 2.00 m compared with 1.96 m for geometry alone. The combined model also reached 1.96 m. Unseen buildings remain untested in this run.

![Localization results at held-out positions](familiar_positions.png)

## Records for the capstone

| Record | What it contains |
|---|---|
| [Full decision report](RESULTS_AND_DECISION.md) | Methods, primary and exploratory results, subgroup uncertainty, limitations and next experiment |
| [Frozen design](PROTOCOL.md) and [follow-up](FOLLOWUP.md) | Original rules and later exploratory analyses |
| [Position split](split.json) and [setup](setup.json) | Rooms, exclusions, sample counts, source and protocol hashes |
| [Primary scores](scores.json) and [fusion scores](fusion_scores.json) | Natural CSI, map, geometry, controls and motion groups |
| [Independent checks](audit.json) and [GPU ledger](gpu.jsonl) | Paired intervals grouped by source and recorded compute use |
| [Synthetic curve](strength_curve.json) | Weaker planted signals, including the injection-off control |
| [Local experiment folder](../../../slam_out/v6_next/familiar_01/) | Saved predictions, model weights, training logs and full run files |
| [Previous control](../v6_next_learnability_2026-12-16/README.md) | Strong synthetic cues and GPU-B corrections |

The documentation copies retain the data needed to interpret the findings even when the local training directory is excluded by Git. The trained weights remain research artifacts. This experiment did not update the robot.

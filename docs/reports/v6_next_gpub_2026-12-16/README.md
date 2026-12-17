# V6-next GPU-B-lite (16 Dec 2026)

**Status: preliminary and inconclusive.** Exploratory learned localization in unseen buildings, using 4,724 GPU s of 6,600.
- V6Loc did not beat the map-only baseline (gain −0.12 m, CI −0.27 to −0.05).
- CSI swaps moved predictions toward the donor at chance (0.51).
- The planted positive control was not learned. This run therefore cannot separate "no information" from "cannot learn".

| document | content |
|---|---|
| [Report](../../../slam_out/v6_next/GPU_B_LITE_REPORT.md) | results, controls, outcome classification, next steps |
| [Amendment and addenda R1–R3](../../../slam_out/v6_next/GPU_B_LITE_AMENDMENT.md) | exploratory status, corrections, budget reductions, validation fixes |
| [Frozen design](../../../slam_out/v6_next/04_dataset_design/gpub_frozen.json) | splits, grid, yaw sectors, gain statistic |

Code: `simulation/v6next/gpub_*.py`. Data and predictions: `slam_out/v6_next/gpub/`. Checkpoints: `D:/kiroshi_cache/v6_next/gpub_ckpt/`.

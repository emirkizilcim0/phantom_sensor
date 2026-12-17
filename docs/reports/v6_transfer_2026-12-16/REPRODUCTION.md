# Running the simulation model and inspecting the evidence

[Results](README.md) · [Offline replay](replay.html) · [Local experiment files](../../../slam_out/v6_next/transfer_01/)

## Inference

The portable file simulation_v6.pt contains the validation-selected two-seed context and shared-filter fusion models, plus both learned region heads. It accepts a batch of float32 tensors. The model is conditional on a person being present. Only the simulated receiver has been tested.

| Input | Shape | Convention |
|---|---|---|
| amplitude | B × 3 × 1000 × 52 | Magnitudes after receiver impairments, before AM1 normalization. Three consecutive 10 s listens at 100 Hz. |
| online_map | B × 3 × 96 × 96 | Occupied, free and unknown from LiDAR through stop three. Each cell is 0.15 m. Increasing columns point forward and increasing rows point left. |
| poses | B × 4 × 2 | Three listening positions followed by the known transmitter coordinates in metres. Origin at stop two. |

```python
import torch
model = torch.jit.load("simulation_v6.pt", map_location="cpu").eval()
with torch.inference_mode():
    mean_xy, region_xy, distribution, search_scores = model(amplitude, online_map, poses)
```

Both outputs are positions in the robot frame. The final two tensors have 24 × 24 cells over 14.4 m. The first is a normalized location distribution. The second holds independent uncalibrated search scores. Do not substitute a static floor plan, simulation truth or an empty-room scan. The file needs no training-room cache at inference. The report replay is a display of saved predictions, independent of PyTorch.

The CPU export was checked against the training implementation and batch sizes 1, 3 and 8. The heatmap mirror and saved context-head outputs were also checked. An earlier single-batch trace failed the variable batch test and was quarantined in the run folder. SHA-256 of the corrected bundle is in audit.json.

## Local reproduction

Commands assume the project root, original GPU-B development caches and the existing Python environment. Scripts use the workspace's simulation code. The run directory contains immutable selections and checkpoints. To reproduce training in a separate copy, start with a fresh transfer_01 output path and preserve the three protocols there before launching. GPU work is ledger limited. No installed checkpoint needs to be replaced.

| Stage | Scripts in simulation/v6next, in execution order |
|---|---|
| Frame, clearance, extraction and data checks | transfer_plan.py, transfer_trace.py, transfer_data.py |
| Primary experiment | transfer_train.py, transfer_test.py, transfer_score.py |
| Separate direction comparison | transfer_axis.py |
| Separate search-region test | region_plan.py, region_readout.py, region_score.py |
| Packaging and checks | transfer_export.py, transfer_audit.py, transfer_replay.py |

The GPU-B map builder now accepts an optional manifest entry and output path so the additional rooms can use a separate cache. The original default output and manifest remain unchanged. The new coordinate convention applies to the transfer pipeline. Original caches and historical measurements are preserved.

Recompute the metrics and integrity checks from local predictions without training or GPU work.

```powershell
python -B simulation/v6next/transfer_score.py
python -B simulation/v6next/region_score.py
python -B simulation/v6next/transfer_audit.py
```

[Room assignments](split.json) · [Additional rooms](region_split.json) · [Model selection](choice.json) · [Model hashes](lock.json) · [Primary protocol and source hashes](hashes.json)

The cumulative ledger records 661.0 seconds of GPU jobs, including path extraction. No remaining GPU allowance was spent after the region test. The audit checks source separation, target round trips, checkpoint hashes, validation scores and matching trial metadata. The study is an exploratory simulation experiment with no hardware validation.

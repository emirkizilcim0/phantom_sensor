# E2-0 reproduction

**Environment**
- Python 3.11.9, torch 2.13.0+cu126, NumPy 2.4.6, scikit-learn 1.6.1.
- NVIDIA GeForce RTX 4060 Laptop GPU (8 GB).
- Windows 11, Git Bash.

**Code state**
- git `39ff83f` (HEAD) plus **uncommitted** study files. Nothing is committed.
- E1 / E1.5:
  - `simulation/robot_testing/e1_data.py`, `e1_render.py`, `e1_train.py`, `e1_eval.py`, `e1_folds.py`;
  - `e15_lab.py`, `e15_eval.py` (unchanged by E2-0).
- E2-0:
  - `simulation/robot_testing/e20_lab.py`, `e20_eval.py`, `e20_preflight.py`, `e20_cpu_representations.py`;
  - `scripts/real_esp32/plan_trials.py`, `record_study.py`, `qc_session.py`.

**Data**
- E1 Stage-1 renders: `D:/kiroshi_cache/v6_e1/stage1_E_v6-centreline-2_r1000000_s1_seg10/` (684 missions; `slam_out/v6/e1/stage1_lock.json`).
- E1.5 single-file caches: `D:/kiroshi_cache/v6_e1/e15_cache/{amp.npy, cfr.npy, maps.npy, small.npz, meta.json}`. Rebuild with `python simulation/robot_testing/e15_lab.py cache` (CPU).
- Folds: `slam_out/v6/e1/folds.json`.

**Seeds**
- Every run uses seed 0: `torch.manual_seed(0)`; NumPy `default_rng([seed, fold, 20])`; GPU generator `1e6·seed + 1000·fold + 2`.
- Fixed generators by purpose:
  - validation donors `[seed, fold, 99]`;
  - test donors `[seed, fold, 7]`;
  - training-subset evaluation `[seed, fold, 5]`;
  - evaluation draw seeds from `e15_lab.eval_draw_seed`.
- Clean CSI is deterministic.

**Commands, in order** (the GPU commands consume budget; do not re-run without approval)
```powershell
python simulation/robot_testing/e20_lab.py params
```
```powershell
python simulation/robot_testing/e20_preflight.py
```
```powershell
python simulation/robot_testing/e20_lab.py run PA PB PC PD NA NB NC ND
```
```powershell
python simulation/robot_testing/e20_lab.py run PB-csi_only PB-geometry_only PB-shuffled_pose SA SB SC SD
```
```powershell
python simulation/robot_testing/e20_eval.py
```
```powershell
python simulation/robot_testing/e20_cpu_representations.py
```

| command | device | what it does / writes |
|---|---|---|
| `params` | CPU | parameter audit |
| `e20_preflight.py` | CPU | `preflight/planted_control_check.json` |
| first `run` | GPU | steps 1–2 |
| second `run` | GPU | B's planted shortcut controls, then the matched shuffled controls in frozen order; the cap stopped it before SB |
| `e20_eval.py` | CPU | `E2_0_RESULTS.json` |
| `e20_cpu_representations.py` | CPU | `cpu_representations.json` |

**Outputs**
- `runs/<NAME>_seed<s>.npz`, per run with 5 folds concatenated:
  - test, validation and training-subset indices and predictions;
  - training metrics and swap results (JSON per fold);
  - test donors, training seconds, best validation loss, parameter count.
- `runs/curves.jsonl`: per fold, every 100 steps: training loss, validation loss, validation accuracy, per-module gradient norms.
- `checkpoints/<NAME>_fold<k>_seed<s>.pt`: best-validation state dict plus configuration.
- `E2_0_GPU_LEDGER.jsonl`: wall time of every GPU process, including stopped ones (estimated conservatively).
- `runs/curves_STOPPED_run{1,2}_partial.jsonl`: curves from the two stopped launches (AM1-E20), kept for transparency and not used in results.

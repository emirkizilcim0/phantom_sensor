# E1.5 B3c: leading experimental presence baseline (record; NOT installed)

Recorded 15 Dec 2026. B3c is a **research baseline** on simulated development data. It is **not** an installed model, and no real-world reliability is claimed.

## Verified numbers (independent re-computation, `preflight/b3c_verification.json`)

| quantity | reviewer | re-computed |
|---|---|---|
| Detections, occupied test missions (draw 16) | 511 / 540 | **511 / 540 (94.63%)** |
| False alarms, empty test missions (draw 16) | 9 / 144 | **9 / 144 (6.25%)** |
| AUC (draw 16) | ≈ 0.978 | **0.9784** |
| Mean recall over the 8 single-draw evaluations, with the original per-fold validation thresholds (draw 16) | ≈ 95.4% | **95.39%** (range 94.4–96.3%) |
| Mean false alarms over the 8 draws | ≈ 6.9% | **6.86%** (range 4.2–11.1%) |

95% cluster-bootstrap intervals (E1.5 `evaluation.json`):
- recall 0.925–0.966;
- false alarms 0.026–0.106.

**Why the per-draw false-alarm range (4.2–11.1%) matters.** Single-observation false alarms vary considerably from one noise realization to the next with only 144 empty missions. The 6.25% headline is one draw.

## What "one observation" is
- **One mission:** the robot listens at three stops, 10 s each, so **30 s of CSI**.
- It drives between stops (0.4 m/s, 1 s turn overhead per leg).
- The median time from the start of listening at the first stop to the end of the third window is **39.3 s**:
  - 38.2 s without an approach leg;
  - 42.5 s with the 1.5 m approach;
  - range 37.0–46.5 s.
- One ESP32 impairment draw (draw 16) per window.
- Decision: one presence probability per mission.

## Model
- **Architecture:** the E1 network family (`simulation/robot_testing/e15_lab.py: build_net(fs=25, use_map=True, rep="dyn")`), 131,860 parameters.
  - Per-stop CSI encoder: 1×1 conv 52→48, then 3 dilated temporal convs with group norm, then attention + std pooling to 64.
  - GRU over 3 stops, then presence head.
  - **Inputs, CSI-only variant:** map, stop positions, Tx and time are zeroed (`variant="csi_only"`), so B3c uses **Wi-Fi only**.
  - The heatmap and side heads exist but receive no loss and are not used.
- **Preprocessing (AM1 dynamic stream):**
  - per window: log amplitude minus each subcarrier's time mean;
  - divided by the window's median absolute packet-to-packet change;
  - clipped to ±30;
  - input: 25 Hz (4-packet mean of 100 Hz), 250 × 52 per stop.
- **Training:**
  - presence BCE only; 1,500 steps; batch 32; AdamW with OneCycle at max learning rate 2e-3; weight decay 1e-4;
  - training draws 0–15 (random per step);
  - checkpoint = lowest validation presence BCE on draws 16–17.
- **Splits:** E1 `slam_out/v6/e1/folds.json` (63 clusters, 5 folds). Test fold k, validation fold (k+1) mod 5, the rest for training.
- **Seed:** 0 (`torch.manual_seed(0)`; NumPy `default_rng([0, fold, 15])`). Single seed.
- **Thresholds:** per fold, the 95th percentile of that fold-model's **validation-empty** predictions (draw 16).

## Saved artefacts
- `slam_out/v6/e1_5/runs/B3c_pres_csionly_dyn_seed0.npz`: test and validation predictions for draws 16–23, with mission indices.
- **No model weights were saved.** E1.5 retained prediction files only.
- To deploy or test on real data, B3c must be **retrained with checkpoint saving** (about 2 GPU-min; not authorized in E2-0). The E2-0 code (`e20_lab.py`) saves checkpoints.

## Reproduction (would use GPU; do not run without approval)
```powershell
python simulation/robot_testing/e15_lab.py run B3c-dyn
```
- Uses the E1.5 caches in `D:/kiroshi_cache/v6_e1/e15_cache`.
- Writes `slam_out/v6/e1_5/runs/B3c_pres_csionly_dyn_seed0.npz`. It refuses to overwrite an existing file, so move the old one to keep it.
- Evaluation (CPU):
  ```powershell
  python simulation/robot_testing/e15_eval.py
  ```
- Code state: git `39ff83f` plus the uncommitted E1.5 files listed in `E2_0_REPRODUCTION.md`.

## Caveats
- **Static empty rooms.** The simulated empty rooms contain no non-human dynamics (fans, doors, pets, other people), so false alarms are **optimistic**.
- **Repeated use of the development data.** The E1 development data have been inspected by three studies, so this is not confirmation.
- **Comparisons are not head-to-head.** v4 and v5e references were trained on the old simulator, possibly including these S3DIS areas.
- **Real-world reliability is unknown** until the real ESP32 study.

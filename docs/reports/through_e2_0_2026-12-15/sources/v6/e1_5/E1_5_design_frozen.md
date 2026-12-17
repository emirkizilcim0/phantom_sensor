# E1.5 design: localization failure diagnosis and presence optimization (FROZEN)

**Frozen** 14 Dec 2026, before any E1.5 experiment was run. Only the Phase 0 audit of the saved E1 predictions had been done.

**Status.**
- Exploratory research. The E1 development results are known, so nothing here is independent confirmation.
- The E1 frozen verdict (FAIL, `../e1/STAGE1_REPORT.md`) is preserved and not re-scored.

**Data**
- Data comes only from E1 Stage 1: 684 rendered missions (`D:/kiroshi_cache/v6_e1/stage1_E_*`), its cached features (`stage1_features`, 24 ESP32 draws at 25 Hz) and the 0.15 m online maps.
- No new rendering.
- Area_6, Proc_49–56, Area_3 / plan["test"] and every sealed set remain untouched.

**Budget**
- At most 1.0 GPU hour of additional time, counting every GPU process and retry.
- Every GPU process appends its wall time to `gpu_ledger.jsonl`. A run that would push the total past 3,300 s is not started; the remaining 300 s is reserve.
- CPU work (audits, v4/v5e inference, linear probes, statistics) does not count against the GPU budget.

## 1. Partitions and evaluation (all experiments)

**Folds and checkpoints**
- Use E1 `folds.json` unchanged: 63 clusters and 5 cluster folds. Test fold k, validation fold (k+1) mod 5, training = the other three.
- Checkpoints and hyperparameters are chosen on validation data only, using the metric listed per model in §3. Test data is never used for selection.

**Draws**
- Training uses impairment draws 0–15, or fresh on-the-fly draws where stated.
- Validation uses draws 16 and 17, as in E1.
- Test uses draws 16–23. Results are reported as both the 8-draw mean (the E1 convention) and **single draw 16** (one physical observation).
- Fresh-draw conditions use seeds that never overlap the training draws.

**Side metrics.** On the 252 complete pairs in 56 clusters:
- balanced accuracy at 0.5;
- pair-ordering accuracy;
- the fraction of pairs with identical decisions;
- a 10,000-resample cluster-bootstrap 95% CI for the gain over the matched control.

**Localization metrics.** On 540 occupied missions: median and P90 error, within 1 m and 2 m, |dx| and |dy|, all in the route frame.

**Presence metrics.**
- Recall and **actual** test false-alarm rate at per-fold thresholds frozen on validation empties (95th percentile).
- Descriptive recall at a matched 5% test false-alarm rate.
- Precision, F1 and ROC AUC.
- Breakdowns by robot-side vs human-side Tx, B vs L motion, and S3DIS vs procedural.
- Cluster CIs.

**Seeds.** One seed per condition unless the budget allows a second for the decisive comparisons (§6). This is stated wherever it applies.

## 2. Hypotheses (explanations of the E1 failure)

| # | Explanation | Tested by |
|---|---|---|
| H1 | Implementation defect (axes, targets, CSI layout, normalization, data flow) | Phase 0 audit, positive control P |
| H2 | Underfitting / optimization (325 steps, heatmap-dominated loss) | A, B (training accuracy, longer training) |
| H3 | Overfitting | A vs B (train − validation gap) |
| H4 | Multitask interference / checkpoint selection | B0 vs B1 vs B0-side-ckpt, linear probes |
| H5 | Information lost by preprocessing (4-packet mean, per-window scaling) | C1 vs C2 (clean 100 vs 25 Hz) |
| H6 | ESP32 impairment destroys the cue | C2 vs C4, then the component ablations C5–C8 |
| H7 | Cross-environment generalization failure (cue is room-specific) | A4/A5 vs C/B (same-scene vs unseen clusters) |
| H8 | Collinear 3-stop trajectory ambiguity | Offline stratification by geometry; L/triangle design (not rendered) |
| H9 | Insufficient dataset diversity (2 mirrored positions per room) | Phase 0 count; learning-curve proxy (train size) if budget allows |
| H10 | Simulator realism (wood-box body, perfectly static empty room) | Audit only (cannot be tested without new renders) |

## 3. Experiments (priority order)

**Common network family.** All networks reuse the E1 network family (`e1_train.build_model`, 131,860 parameters): per-stop CSI encoder, map encoder, GRU over stops, and heads. A dedicated objective is the same network with the other losses switched off, so capacity is identical. The side network without a map (A-series) feeds zeros to the map branch. At 100 Hz the encoder's fixed 4-packet mean is replaced by a learned stride-4 convolution, which can represent the mean exactly. This is the only architectural change. Training uses AdamW with OneCycle at 2e-3, weight decay 1e-4, batch 32 and **1,500 steps** for every B/C condition; E1 used about 325.

### A. Can the model learn at all? Memorization
- **Data.** 32 complete pairs (64 missions) drawn with a fixed seed from the training clusters of fold 0 (folds 2–4). A fixed set of 16 validation pairs comes from fold 1.
- **Network.** Side loss only, no map, no dropout (E1 has none), no weight decay, Adam 1e-3, full batch, 1,000 steps.
- **Runs.**
  - **A1:** impaired CSI fixed to draw 0 from the cached features.
  - **A2:** clean 25 Hz, fixed.
  - **A3 (positive control P):** impaired draws with a synthetic cue added to the clean CFR **before** impairment, at the stop nearest the person (s3 if ahead, s1 if behind). The cue is a 0.25 Hz modulation of relative depth 0.01 with a zero-mean subcarrier pattern cos(2π·3k/52), so it survives the per-packet AGC. A depth of 0.01 matches the person's own near-stop variation (0.003–0.015).
  - **A4:** fresh impairment draws every step (25 Hz), evaluated on the same 64 missions at held-out draws. This asks whether the model recognizes the same scenes under new noise.
- **Logged** every 50 steps: training and validation loss and accuracy, prediction distribution, per-module gradient norms, CSI-embedding variance across samples, within-pair |logit difference|, and activation mean/std.
- **Criteria.**
  - Memorization succeeds if training pair accuracy is ≥ 0.95 (A1, A2).
  - A4 recognition succeeds if held-out-draw accuracy on the trained missions is ≥ 0.80.
  - If A1 **and** A2 fail to memorize, stop and debug before any B/C run (H1/H2).

### P. Positive control, cross-room
- Same cue as A3, fresh draws, 5 folds, side loss only, 1,500 steps.
- **Pass:** side balanced accuracy ≥ 0.80 (8-draw mean). A pass shows that the data path, labels, folds, network and evaluation can learn **and generalize** a consistent, impairment-surviving cue of person-signal size.
- A failure means an implementation or optimization defect (H1/H2).

### B. Separated objectives (cross-room, cached E1 features at 25 Hz, draws 0–15)

| run | losses | checkpoint selected on |
|---|---|---|
| B0 | heat + side + presence (E1 multitask, 1,500 steps) | total validation loss (E1 rule); **also** saved at best validation side BCE |
| B1 | side only | validation side BCE |
| B1s | side only, shuffled-CSI control (occupancy-matched donors) | validation side BCE |
| B2 | heat only | validation heat CE |
| B2m | heat only, map-only control | validation heat CE |
| B3 | presence only (full inputs) | validation presence BCE |
| B3c | presence only, CSI-only inputs | validation presence BCE |

**Linear probes (CPU).**
- Logistic regression on frozen GRU states, fit on the training missions and scored on test, all folds.
- Side ← B3 state, presence ← B1 state, side ← B0 state.

**Multitask interference** is supported if B1 beats B0-total-checkpoint by ≥ 0.05 side accuracy with a CI lower bound > 0, or if the side probe on B0 beats B0's own side head by the same margin.

### C. Where is the spatial information lost?
Side only, B1 network, 5 folds, **fresh on-the-fly draws** from a GPU port of `esp32_impair`. The port is validated against the NumPy original (§5) before use. All four conditions use the same missions, labels, listening time and splits.

| run | CSI |
|---|---|
| C1 | clean, 100 Hz |
| C2 | clean, 25 Hz (4-packet mean) |
| C3 | impaired, 100 Hz |
| C4 | impaired, 25 Hz |

**Decision rules**
- **Downsampling loss (H5):** C1 − C2 ≥ 0.05 with CI lower bound > 0.
- **Impairment loss (H6):** C2 − C4 ≥ 0.05 with CI lower bound > 0.
- **Generalization failure (H7):** C1 and C2 also fail (< 0.60) while A2 memorizes.

**Impairment ablation.** Only if C2 is at least 0.60 and beats C4 by ≥ 0.05, add one impairment at a time to the C2 pipeline at the established settings:
- C5: additive noise (SNR 15–30 dB);
- C6: AGC with jitter and steps;
- C7: integer I/Q quantization at the AGC target magnitude;
- C8: packet loss.

Phase and phase slope do not change amplitude except through quantization; complex I/Q representations are marked pending. Noise is never weakened to improve accuracy.

### D. Presence comparison (no installation)

**Models compared**
- B3 and B3c at 1,500 steps, single seed.
- E1 csi_only and E1 main, from the saved predictions.
- v4 (`slam_out/csi_presence_free_v4.pt`) and v5e (`slam_out/csi_fix/csi_presence_free_v5e.pt`), inference only, on CPU.

**How v4 and v5e are scored**
- 4 s windows at 100 Hz with hop 0.25 s across each 10 s stop, from the same E1 test missions impaired with `esp32_impair` at the cached draw seeds 16–23.
- Mission score = max over all windows of all three stops (any-alarm semantics); mean over windows is secondary.
- The same validation-calibrated per-fold threshold rule and the same test missions.
- **Limitation, stated in advance.** v4 and v5e were trained on the old box-wall simulator, including S3DIS Area_1/2/4/5 missions. E1's S3DIS development rooms come from these areas, so their environments may overlap (favouring v4/v5e) while the simulator differs (disfavouring them). Their numbers are a reference, not a fair head-to-head.

**Other analyses**
- **Single draw vs 8-draw mean** for B3/B3c. E1 predictions exist only as 8-draw means, so their single-draw value is unavailable and is reported as such.
- **"Strongest presence model under a fair comparison":** the highest validation-calibrated recall whose actual test false-alarm rate is ≤ 0.08, with AUC as the tie-break. This is restricted to models trained only on E1 training folds: B3, B3c and E1 csi_only/main.

### E. Generalization questions and strata (CPU, offline)

| question | support in the current data |
|---|---|
| Q1: memorize observations | A1, A2 |
| Q2: same scenes under unseen noise | A4 |
| Q2b: same room, same positions, other motion realization | train on B, test on L within the A set (positions repeat, so this is **not** unseen positions) |
| Q3: unseen positions in familiar rooms | **Not supported.** Each room has at most 2 mirrored positions, reused for both Tx and both motions. Reported as a limitation; nothing is split by noise draws or windows. |
| Q4: unfamiliar room groups | B/C (5-fold clusters) |
| Q5: genuinely unseen buildings | the procedural subset (one building per cluster) |

**Exploratory strata** for the best side model and for P, with n and cluster CIs:
- robot-side vs human-side Tx;
- B vs L;
- S3DIS vs procedural;
- approach vs none;
- wall material;
- Tx–route distance (tertiles);
- person perpendicular distance (tertiles);
- stop spacing.

Geometry is used only for stratification.

### F. Non-collinear route (design only, no rendering)
A written follow-up experiment: L-shaped and triangular sequential routes. Same constraints as E1: one Rx, one robot, one Tx, causal maps, equal listening time, continuous motion, every-scan never-seen audit.

## 4. Acceptance language
- Every E1.5 result is labelled **exploratory**.
- A cross-room side result counts as "learnable signal" only if it reaches balanced accuracy ≥ 0.60 and a gain ≥ 0.05 over shuffled CSI, with a cluster-CI lower bound > 0. These are the E1 thresholds, reused as a yardstick, not as a new verdict.
- Clean-CSI results are never presented as deployment performance.
- Presence results are never presented as localization.

## 5. Port validation (before C/P)
On 20 windows × 8 draws, the GPU port and NumPy `esp32_impair` must match within 5% (relative) on:
- the median amplitude;
- the median temporal std per subcarrier;
- the median |packet-to-packet log difference|.

If they do not match, C and P use the NumPy implementation on CPU (precomputed draws) instead, with fewer draws.

## 6. Budget plan
1. Measure the step time on the first run.
2. Order: A1–A4 → P → C2, C4 → B0, B1, B1s → C1, C3 → B2, B2m, B3, B3c → second seed for (B1, B1s, C2) → ablations C5–C8.
3. Anything that does not fit is marked **pending**. Controls are never dropped when their main run is reported.

---
## Amendment AM1: dated 14 Dec 2026, 19:15, written before any AM1 result

### What happened under the original plan
- **A1–A4 (memorization).** The network memorizes the training scenes, including under fresh noise draws. It does not generalize to unseen clusters, and that includes the planted cue (A3: validation pairs 0.59).
- **P (positive control).** Folds 0–1 overfit: training side BCE fell to about 0.1 while validation BCE rose to about 2.6.
- **Frozen rule.** P failing points to an implementation or optimization defect, so I stopped the GPU job after P folds 0–1 (180 s logged).

### CPU debug check
`audit/cue_detectability.json`: a fixed matched filter for the synthetic cue reaches
- 0.986 pair accuracy after full impairment at 25 Hz;
- 0.980 at 100 Hz;
- 0.46 with no cue.

So the cue survives the data path, and the failure lies in learning. This check applies only to the synthetic cue and is not a localization method.

### Deviation D1: port validation
- The first port check (20 windows × 8 draws) missed its tolerance on one statistic: 5.4% against the 5% limit.
- A larger check passed: 60 windows × 16 draws, maximum difference 1.4%; at fixed SNR, maximum 0.9%. See `audit/port_check_large.json`.
- The port is used. The first check is reported as failed.

### Hypothesis: the E1 input representation
- E1 scales each window by one median, which keeps the static frequency profile. Log values span about ±1 across subcarriers.
- The person's temporal variation is about 0.01 in log units. It reaches the encoder about 100× smaller than the static profile.
- The static profile is scene-specific, so it makes scene memorization the easiest solution.

### AM1 representations
These are normalizations, not physics formulas. They match installed v4's normalization.

| rep | input |
|---|---|
| `e1` | unchanged |
| `dyn` | log amplitude minus each subcarrier's time mean, divided by the window's own median absolute packet-to-packet change, clipped to ±30 |
| `both` | `e1` and `dyn` concatenated (104 channels) |

Parameters:
- `e1` and `dyn`: 131,860 at 25 Hz (142,728 at 100 Hz);
- `both`: 134,356 at 25 Hz (177,724 at 100 Hz).

### Procedure
1. **Debug, folds 0–1 only, labelled DEBUG:** P-dyn and P-both. Keep the representation whose mean validation side BCE (validation data only) is lower. The test folds of these debug runs are not inspected for the choice. If neither reaches validation BCE < 0.60, P still fails: record that as an unresolved pipeline or learner defect, and spend the remaining budget on the learner question rather than C/B.
2. **Full matrix with the chosen representation, in priority order:**
   1. P (5 folds);
   2. C2 (clean, 25 Hz);
   3. B1 (cached impaired, 25 Hz — the exact E1 data; replaces C4 as the impaired 25 Hz condition) with control B1s;
   4. B0 (multitask);
   5. B3 and B3c (presence);
   6. C1 (clean, 100 Hz);
   7. B2 and B2m (heatmap).

   E1-representation B1 is run if the budget allows, as the representation contrast.
3. Thresholds and criteria are unchanged.

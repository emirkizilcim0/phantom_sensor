# E1.5 Phase 0 audit (14 Dec 2026)

The E1 verdict (FAIL) is preserved, and nothing in E1's outputs was changed.

This audit distinguishes three kinds of finding:
- **verified defects**, confirmed by a test;
- **verified facts**, checked and found correct or merely limiting;
- **hypotheses**, which need experiments.

## 1. Reviewer findings: all reproduced exactly (`reviewer_findings.json`)

| finding | reviewer | reproduced |
|---|---|---|
| Pairs with both positions correct / both incorrect / same decision | 9 / 5 / 238 | 9 / 5 / 238 (94.4% same decision) |
| Pair labels equal the side of the target (x > 0) | — | yes, for all 252 pairs |
| Main model predicts "ahead" | — | for 89.3% of paired missions |
| Wi-Fi-only presence, robot-side Tx (validation-calibrated) | 82.6% recall, 11.1% FA | 82.6%, 11.1% (270 occupied, 72 empty) |
| Wi-Fi-only presence, human-side Tx | 98.1% recall, 5.6% FA | 98.1%, 5.6% |
| Wi-Fi-only at the matched test operating point | ≈ 87% at 5.6% | 87.0% at 5.6% |

## 2. Verified defects

**D-1: the input representation buries the dynamic signal (major).**
- **What E1 does.** `E1Net` feeds log(amplitude / one median per window). This keeps the static frequency profile, which spans about ±1 in log units across subcarriers. The person's temporal variation is 0.003–0.015, about 100× smaller.
- **Effect: memorization.** The network memorizes scenes: training BCE falls to about 0.1 even on fresh noise draws. It does not learn a planted, impairment-surviving cue of person-signal size. Positive control P (E1 representation) fails: on folds 0–1, validation BCE rises from 0.70 to 2.6.
- **Effect: the cue is detectable.** A fixed matched filter detects the same cue after impairment in 98.6% of pairs (`cue_detectability.json`). The failure is therefore in learning, not in the data.
- **Fix.** Replacing the input with a self-normalized dynamic stream fixes it: log amplitude minus each subcarrier's time mean, over the window's own packet-to-packet noise, as in installed v4. P then reaches validation BCE 0.001 on unseen clusters (AM1 debug, folds 0–1).
- **How it arose.** I introduced this representation in E1 on purpose, so as not to discard the static profile. The rationale was reasonable, but the network family cannot use the dynamic signal under it.

**D-2: optimization budget and checkpoint selection (verified; effect tested in B).**
- E1 trained about 325 optimizer steps per model (25 epochs × 13 batches).
- The total loss is dominated by heatmap cross-entropy (about 8.3 nats at chance, against 0.69 for side).
- E1's checkpoints were selected on total validation loss: best values 7.5–8.3, almost all heatmap.
- The side head could therefore be selected at any point, including untrained. Test side outputs had a standard deviation of 0.03.

## 3. Verified correct

**Coordinates and labels**
- **Route frame.** The direction is consistent for all 684 missions (s1.x < 0 < s3.x). The side label equals the sign of the target's x.
- **Heatmap.** `to_cell` maps row to y and column to x, matching the model's coordinate buffer and the map rasterizer. One conversion function serves both training and evaluation (E1 A3 test).

**CSI handling**
- **CSI ordering and decimation.** `reshape(250, 4, 52).mean(1)` averages 4 consecutive packets per subcarrier, and the subcarrier axis is preserved.
- **Impairment port.** The GPU port of `esp32_impair` matches the NumPy original to within 1.4% (960 window-draws). The first, smaller check missed by 0.4 points (deviation D1).

**Maps**
- Approach is a per-room property: no room mixes missions with and without approach. The per-room map therefore matches every mission's timeline.
- Maps, stop positions and Tx are **identical for both members of a pair**, so the map cannot provide a side shortcut. Side information can only come from CSI.

**Draws.** Training uses draws 0–15. Validation uses draws 16–17, on missions from another fold. Test uses draws 16–23, averaged, on test-fold missions. There is no mission overlap.

## 4. Verified facts that limit the study (not defects)

- **Positions.** Each room has at most 2 person positions, mirrored ±x and reused for both Tx and both motions. Within-room generalization to unseen positions **cannot be tested**.
- **Impairment scale.**
  - SNR is drawn independently per 10 s window, U(15, 30) dB.
  - Per-packet AGC gain jitter has standard deviation 0.063 (log).
  - Integer I/Q at magnitude about 13.3 gives about 2% quantization per component.
  - Per-sample noise therefore exceeds the person's variation. The signal is recoverable only by integrating over time and subcarriers (`cue_detectability.json`).
- **Empty vs occupied rendering.**
  - Empty windows are one ray trace repeated, a perfectly static channel. Occupied windows are retraced every 0.1 s with the person moved.
  - Phase 3 showed that a still person produces about 1e-6 temporal variation, so retracing itself injects no variation.
  - However, the simulated empty room has **no non-human dynamics** (fans, doors, other motion). Presence results are therefore optimistic relative to real rooms. This is a simulator realism limitation (H10).
- **Averaging.** E1 evaluation averages 8 independent impairment draws per mission. This is more optimistic than one physical observation; quantified in Phase 6.

## 5. Hypotheses carried into experiments

H2–H9, as listed in `E1_5_design_frozen.md` §2.

# E2-0 preflight audit (CPU, 15 Dec 2026, before any E2-0 training)

## 1. Reviewer findings on the planted control: verified exactly (`preflight/tx_direction_check.json`)

| fold | Tx closer to stop 3 (reviewer) | re-computed |
|---|---|---|
| 0 | 16/52 | 16/52 |
| 1 | 24/52 | 24/52 |
| 2 | 28/52 | 28/52 |
| 3 | 22/48 | 22/48 |
| 4 | 26/48 | 26/48 |
| total | 116/252 (stop 1: 136) | 116/252 |

- **My earlier claim was incomplete.** It said the control was "balanced (46%)". That figure is pooled only; per fold the imbalance reaches 0.19.
- The alternative bit, Tx left of the route, is equally imbalanced (28/52, 24/52, 36/52, 18/48, 22/48), so it does not help.
- The two members of every pair share stops, Tx and map, which was verified for all 252 pairs.

## 2. Correction applied (frozen in `E2_0_DESIGN_FROZEN.md` §3)

**Primary metric: g-stratified balanced accuracy.** This is the mean of the pair balanced accuracy within g = 0 and g = 1, where g = Tx closer to stop 3.

**Proof that any CSI-only rule scores exactly 0.5 under it**
- Within g = 1, the cue sits at s3 for the ahead member.
- Within g = 0, the cue sits at s3 for the behind member.
- Any function of the cue stop is therefore right in one stratum exactly when it is wrong in the other.

**Training loss** is weighted to equalize the g strata *within the training partition*. g is computable from the geometry inputs, so this leaks no labels.

**Shortcut baselines, computed** (`preflight/planted_control_check.json`)

| baseline | result |
|---|---|
| Cue-stop-only rule, learned on the training folds | raw balanced accuracy by fold 0.31 / 0.54 / 0.46 / 0.54 / 0.46 (pooled 0.46); g-balanced 0.50 in every fold |
| Geometry only | 0.50 exactly, because pair members have identical geometry |
| Oracle (cue stop + g) | 1.00 |

**Exact cue placement, checked through the real `Ctx2.csi` code path** (with vs without the cue):
- 540/540 occupied missions correct; 144/144 empty missions untouched.
- Re-checked after vectorizing the cue: still 540/540 and 144/144.

**Difficulty check.** A fixed linear matched filter finds the cue stop in 89.9% of clean missions, because natural breathing near 0.25 Hz competes with the cue. The task is learnable but not trivial.

**Donors.** 0 partition or cluster violations across all 5 folds and all 3 partitions (occupancy-matched).

## 3. Parameter audit (`preflight/param_audit.json`)

All parameters receive gradient in a forward and backward pass.

| arch | trainable | ratio | adjustment (made before results) |
|---|---|---|---|
| A | 108,066 | — | none (E1.5 reference family) |
| B | 111,674 | B/A 1.033 | GRU 96 → 88 to offset the FiLM parameters |
| C | 109,665 | C/A 1.015 | feed-forward width 128 → 112 |
| D | 114,209 | D/C 1.041; D/B 1.023 | feed-forward width 128 → 112 |

The heatmap and presence heads of the E1 family are removed in E2-0 (side-only task), so only parameters that take part in the evaluated prediction are counted.

## 4. Information available to each model (identical)

**Per stop**
- AM1 dynamic CSI [250 × 52];
- geometry [stop x, stop y, Tx x, Tx y, end time], route frame, E1 scaling;
- LiDAR map at the end of the stop [3 × 64 × 64].

**Where geometry enters**
- A/B: in the GRU (A only there; B also inside the encoder through FiLM).
- C/D: after the Transformer (C only there; D also added to every token).
- The maps enter A/B in the GRU and C/D after the Transformer.
- Inputs are raw coordinates only.

## 5. B3c presence baseline: verified (`preflight/b3c_verification.json`)
- 511/540 recall and 9/144 false alarms; AUC 0.9784.
- Mean over 8 single draws: recall 95.39%, false alarms 6.86%.
- **No weights saved** (predictions only). See `E1_5_PRESENCE_BASELINE.md`.

## 6. Execution incidents (ledger-recorded)
1. **First launch:** the per-sample cue loop ran at 91 s per fold. Stopped after 240 s; the cue was vectorized and re-verified.
2. **Second launch:** stopped after 90 s to apply AM1-E20 (planted shortcut controls only for architectures ≥ 0.80), written before any planted result was computed.
3. **AM2-E20:** matched shuffled controls only for natural accuracy ≥ 0.60 (they cannot change a below-threshold verdict), written before any natural result was computed. The run was stopped right after NAT_D (1,393 s).

The partial curves of the stopped launches are kept as `runs/curves_STOPPED_run{1,2}_partial.jsonl` and are not used in results.

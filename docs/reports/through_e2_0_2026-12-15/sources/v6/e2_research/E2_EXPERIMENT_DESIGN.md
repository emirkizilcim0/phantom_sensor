# E2 experiment design (proposal; NOT frozen, NOT launched)

**Status.** Prepared 14 Dec 2026. It becomes frozen only when you approve it, and it must be re-dated then.

**Development data status.** E1's development missions have now been inspected through E1, E1.5 and this research. **Every E2 result on these data is exploratory.** Confirmation needs:
- data rendered after the design freeze, in buildings never used for decisions;
- or, with separate authorization, the sealed sets (Area_6, Proc_49–56), which stay untouched until then.

## 1. Research questions, smallest matrix first

**Stage E2-0** uses existing E1 renders only, with no new rendering.

| Q | question | runs |
|---|---|---|
| Q1 | Does early geometry conditioning or cross-stop token attention learn **transferable natural** along-route information that the current network cannot? | 2 × 2 factorial on **clean** 25 Hz AM1 CSI, side task, 5 folds |
| Q2 | Can each architecture learn a cue that needs a **geometry × CSI interaction**? This is the precondition for Q1 to be meaningful. | the same 4 architectures on the planted geometry-conditional control |
| Q3 | Does pair-difference supervision reduce fingerprint learning? | the best Q1 architecture ± pair loss |
| Q4 | If any Q1 model reaches ≥ 0.60 on clean CSI: does it survive ESP32 impairment? | best architecture on impaired CSI (cached draws) plus its shuffled-CSI control |

**The 2 × 2 factorial (equal parameter budget ± 5%, same optimizer and steps)**

| | late geometry (after pooling) | early geometry (added to tokens / FiLM inside the encoder) |
|---|---|---|
| **pooled per-stop vector + GRU** | **A** = E1.5 B1_dyn network (reference) | **B** = A with geometry FiLM on every encoder layer |
| **30 tokens + cross-stop Transformer** | **C** = GCT with geometry added only to [CLS] | **D** = GCT (proposal §1) |

**Fixed across all runs**
- AM1 dynamic input, 25 Hz.
- E1 folds; draws as in E1.5.
- 1,500 steps, AdamW at 2e-3 with OneCycle, batch 32.
- Seed 0, then seed 1 for any run that passes.
- Checkpoint chosen on validation side BCE.
- Identical packet budget, listening time and missions.

**Planted geometry-conditional control (Q2)**
- **Rule.** A 1% zero-mean-across-subcarriers 0.25 Hz modulation is added before impairment. It goes at the end stop **nearer to the Tx's along-route coordinate** if the person is ahead, otherwise at the farther end stop.
- **Why.** The label then needs CSI × geometry. CSI alone or geometry alone gives 50%.
- **Variation.** The Tx's along-route sign varies across rooms and Tx placements. Checked on CPU: the Tx is ahead in 46% of the 252 pairs, and both signs occur in 25 of 56 clusters, so the control is not degenerate.

**Stage E2-1** needs new rendering and your approval: arbitrary 2D positions, plus non-collinear routes. See `E2_DECISION_TREE.md` and §5.

## 2. Controls (every stage)

For any run that passes, these are run with identical training:
- map-only, geometry-only and CSI-only;
- occupancy-matched shuffled CSI and shuffled pose;
- the **matched late-fusion** twin (C for D, A for B);
- the planted positive controls;
- the counterfactual **pair swap**: the CSI of one member in the partner's context. Report the change in prediction, the flip rate, and the follows-CSI rate *only when contexts differ* (E1's follows-CSI rate was degenerate because the contexts were identical).

## 3. Metrics

**Along-route side (existing pairs)**
- Balanced accuracy and pair ordering.
- The **same-decision fraction**: E1 was 94%, the collapse signature.
- Cluster-bootstrap CI of the gain over shuffled CSI.

**2D localization (Stage E2-1; also reported, descriptively, in E2-0 for the heatmap variant)**
- Median and P90 error; within 1 m and 2 m.
- |dx| and |dy|.
- **Paired gain over the stronger of map-only and shuffled CSI**, with a cluster CI.
- Calibration of the heatmap: the fraction of targets inside the 50/80/95% highest-probability regions.
- Risk–coverage curve of the reliability head.

**Pitfall guard**
- Every E1 pair has both members within 2 m of their midpoint.
- **Within 2 m is never a primary success metric on mirror-pair data.**
- On arbitrary-position data, within 2 m is reported together with the gain over map-only.

**Presence**
- ROC-AUC and PR-AUC.
- Recall at validation-calibrated thresholds, with the actual held-out false-alarm rate.
- Recall at a matched 5% false-alarm rate.
- Single observation (one draw) as primary; the 8-draw mean as secondary.
- Abstention.

**Strata (exploratory; n and cluster CIs)**
- S3DIS vs procedural.
- B vs L motion.
- Wall material.
- Person-distance tertiles.
- Tx-side.
- Route geometry (E2-1).

## 4. Acceptance rules (proposed; to be frozen on approval)

**E2-0 (exploratory, development data)**

| claim | rule |
|---|---|
| Architecture is capable (precondition) | Planted geometry-conditional control: balanced accuracy ≥ 0.80 |
| Transferable natural side information (clean) | Balanced accuracy ≥ 0.60 **and** gain over shuffled CSI ≥ 0.05 **and** cluster-CI lower bound > 0 |
| Early conditioning helps | (D − C) ≥ 0.05 with CI lower bound > 0, **or** (B − A) ≥ 0.05 with CI lower bound > 0, on clean CSI |
| Tokens / cross-stop attention help | (C − A) or (D − B) ≥ 0.05 with CI lower bound > 0 |
| Survives impairment | The passing model on impaired CSI meets the transferable-information rule |
| INCONCLUSIVE | Any CI half-width > 0.10 |

A binary side result is **never** reported as 2D localization.

**E2-1 (2D localization on new data; confirmatory only on buildings rendered after the freeze)**
- **Primary:**
  - median 2D error reduction over the stronger of map-only and shuffled CSI ≥ **0.30 m**, with CI lower bound > 0;
  - **and** pair-ordering accuracy ≥ 0.60 on the subset of along-route and perpendicular pairs;
  - **and** a mean pair-swap prediction change > 0.5 m.
- **Secondary:** within 1 m and 2 m, P90, |dx| and |dy|, heatmap calibration, reliability.
- **Map-prior rule:** improvements that also appear in map-only (within CI) do not count as Wi-Fi localization.

## 5. Statistical power

**E2-0 side task, existing 252 pairs / 56 clusters.** From E1 `power.json` (same pairs and clusters):

| true accuracy | P(PASS) |
|---|---|
| 0.60 | 0.40–0.57 |
| 0.65 | 0.87–0.99 |

So E2-0 can detect a **moderate** effect (≥ 0.65) but is underpowered at 0.60. A null result excludes effects ≥ about 0.62 with reasonable confidence: E1.5's CIs have half-widths of 0.02–0.04.

**E2-1 2D**
- E1's cluster CI half-width for a median-error difference was ±0.27 m (63 clusters, 540 missions), so SE ≈ 0.14 m.

| true gain | P(estimate ≥ 0.30 m and CI lower bound > 0) |
|---|---|
| 0.5 m | ≈ 0.9 |
| 0.3 m | ≈ 0.5 |

- The arbitrary-position dataset should therefore have **≥ 60 clusters and ≥ 8 positions per room**, so that within-room position variance does not dominate.

## 6. Leakage controls
- Use the E1 `folds.json` clusters. Room-overlap groups never cross partitions.
- Validation is used for **all** selection; the test folds are never looked at for choices.
- Each architecture gets the same single hyperparameter setting. **No tuning on development test folds.**
- Pairs act only through losses; no inference input carries pair, seed, ordering or generator information.
- Impairment seeds are fixed per mission key (`stable_seed`), and training and test draws are disjoint.
- Planted controls are generated on the fly from fixed seeds and never mixed into natural-data runs.

## 7. Budget

| stage | GPU | rendering | needs approval |
|---|---|---|---|
| E2-0 Q1 + Q2 (8 runs) + 1 shuffled control | ≈ 25 min | 0 | yes (GPU) |
| E2-0 Q3 + Q4 (conditional) + seed 1 | ≈ 20 min | 0 | yes |
| E2-1 arbitrary positions, straight route, 60 rooms × 8 positions × 1 Tx × B | ≈ 30 min training | ≈ 4 h (480 occupied missions × 30 s) + empties | yes |
| E2-1 + L-route and triangle (same positions) | ≈ 45 min training | + ≈ 8 h | yes |

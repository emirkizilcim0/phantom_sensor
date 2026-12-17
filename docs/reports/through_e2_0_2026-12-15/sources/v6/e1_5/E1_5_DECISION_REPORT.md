# E1.5 decision report: localization failure diagnosis and presence optimization

14 Dec 2026. The study is **exploratory**: E1's development data were already known. The E1 verdict (**FAIL**) is preserved unchanged.

**Files**
- Design: `E1_5_design_frozen.md`, including amendment AM1 and deviation D1.
- Audit: `audit/PHASE0_AUDIT.md`.
- Results: `evaluation.json`, `memorization/*.json`, `runs/*.npz`, `runs/curves.jsonl`.

**Budget.** 2,679 GPU s (44.7 min) of the 60 min allowed, counting every process, including the stopped run. Ledger: `gpu_ledger.jsonl`. No rendering. Nothing installed. Sealed sets untouched.

## 1. Headline

1. **E1 had a real learning-pipeline defect.**
   - Its input scaling kept the static room profile about 100× larger than the person's dynamic signal. The network memorized rooms and could not learn even a **planted, person-sized cue that survives ESP32 impairment**.
   - A fixed matched filter detects that cue in 98.6% of pairs.
   - With a self-normalized dynamic input (AM1), the same 132 k-parameter network learns the cue and generalizes it to unseen clusters: **0.994** balanced accuracy (CI 0.986–1.000), uniform across every stratum.
2. **Natural along-route side information does not transfer across rooms in these data, even noise-free.**
   - The best natural result is 0.51 against 0.50–0.51 for shuffled CSI.
   - Within a scene, the positions are separable: 97–100%.
   - The limit is identifiability and diversity of the current measurement set. It is **not** ESP32 impairment, downsampling, multitask interference or optimization.
3. **Presence improved and is measured on single observations** (presence, not localization).
   - The dedicated Wi-Fi presence network (AM1) reaches **94.6% recall at an actual 6.2% false-alarm rate** (AUC 0.978) from one 30 s mission.
   - E1's Wi-Fi-only model: 90.4% at 8.3%, using 8 observations averaged.
   - v5e: 84.6% at 5.6%. v4: 70.9% at 6.9%.

## 2. Phase 0 audit (details: `audit/PHASE0_AUDIT.md`)

**Reviewer findings: all reproduced exactly**
- Pairs: 9 both correct, 5 both wrong, 238 the same decision.
- Robot-side Tx: 82.6% recall at 11.1% FA. Human-side Tx: 98.1% at 5.6%.
- Matched operating point: 87.0% recall at 5.6% FA.

**Verified defects**
- **D-1:** input representation (above).
- **D-2:** about 325 optimizer steps per model, and checkpoints chosen on heatmap-dominated total loss.

**Verified correct**
- axes and labels; heatmap alignment; subcarrier order and decimation;
- fold separation; per-room maps for missions with and without approach;
- the impairment port (≤ 1.4% after deviation D1).

**Limitations**
- Each room has at most 2 mirrored person positions.
- The simulated empty room is perfectly static.
- Per-sample noise exceeds the person's signal, so the signal is recoverable only by integration.

## 3. Can the model learn? (Phase 2)

| run | data | trained missions, same input | trained missions, new noise draws | unseen-cluster pairs |
|---|---|---|---|---|
| A1 | impaired, fixed draw (E1 representation) | **1.000** | 0.609 | 0.469 |
| A2 | clean, fixed (E1 representation) | 0.969 | 0.969 | 0.656 |
| A3 | planted cue + fresh impairment (E1 representation) | — | 1.000 | 0.594 |
| A4 | natural, fresh impairment (E1 representation) | — | 1.000 | 0.531 |
| A3-dyn | planted cue (AM1) | — | 0.984 | **0.969** |
| A4-dyn | natural (AM1) | — | **1.000** | 0.438 |

(32 training pairs, 16 unseen-cluster pairs, side loss only, no map, 1,000 steps.)

**What this answers**
- **Q1, memorization: yes.**
- **Q2, the same scenes under unseen noise: yes** (A4, A4-dyn: 100%). The natural side difference **survives ESP32 impairment for familiar scenes**.

**Training statistics**
- Gradients reach the CSI encoder in every run (first-step norm 0.46–27).
- Embeddings never collapse (variance 0.14–1.3).
- The within-pair logit gap on trained scenes grows to 7–22.

**Interpretation**
- With the E1 representation, even the planted cue was memorized per scene rather than learned: unseen clusters 0.594.
- With AM1 it generalizes from 32 pairs (0.969). Natural CSI does not (0.438).

## 4. Cross-room comparisons (5 cluster folds; 252 pairs, 56 clusters; 8-draw mean)

**Side accuracy**

| run | what | side bal. acc (95% CI) | gain over shuffled CSI (CI) | same-decision |
|---|---|---|---|---|
| **P_cue010_dyn** | planted cue, impaired, AM1 | **0.994** (0.986–1.000) | +0.484 (0.469–0.498) | 0.01 |
| C2_clean25_dyn | natural, **clean**, 25 Hz | 0.474 (0.436–0.513) | −0.036 (−0.078–0.007) | 0.64 |
| C1_clean100_dyn | natural, **clean**, 100 Hz, learned front end | 0.488 (0.456–0.519) | −0.022 (−0.056–0.011) | 0.80 |
| B1_side_dyn | natural, ESP32-impaired (E1 cached draws), side only | 0.506 (0.488–0.524) | −0.004 (−0.024–0.015) | 0.94 |
| B1s_side_shuffled_dyn | shuffled-CSI control | 0.510 (0.498–0.524) | — | 0.96 |
| B0_multitask_dyn (total-loss checkpoint) | E1 multitask, AM1, 1,500 steps | 0.504 (0.484–0.524) | −0.006 | 0.92 |
| B0_multitask_dyn (side checkpoint) | same run, side checkpoint | 0.514 (0.487–0.540) | +0.004 | 0.88 |
| B1_side | natural, impaired, **E1 representation** | 0.500 (constant output) | −0.010 | 1.00 |

**Seed 1 (design §6)**

| run | seed 1 | seed-mean gain over shuffled |
|---|---|---|
| B1_side_dyn | 0.504 | +0.010 (−0.004–0.025) |
| B1s (control) | 0.496 | — |
| C2_clean25_dyn | 0.510 | −0.018 (−0.054–0.020) |

**Single observation** (draw 16 only) matches the 8-draw mean within 0.01 for every side run.

**Hypothesis classification (measured evidence)**

| hypothesis | finding |
|---|---|
| **H5, downsampling** | Contradicted. Clean 100 Hz 0.488 vs clean 25 Hz 0.474; both at chance. |
| **H6, ESP32 impairment** | Contradicted as the cause. Clean CSI fails as badly as impaired. The C5–C8 ablations were not run because their frozen precondition (C2 ≥ 0.60 and beating C4 by ≥ 0.05) failed. |
| **H4, multitask interference** | Contradicted for side. The dedicated side network (0.506) does not beat the multitask network (0.504 / 0.514). Linear probes find no side information in any representation: B0 0.520 (CI 0.484–0.558), B3 0.484, B1 0.472. |
| **H2, underfitting** | Contradicted. Training loss reaches near zero; validation does not follow. |
| **H3 / H7, overfitting to the environment** | Supported. Scene-level memorization plus chance on unseen clusters. |

**Strata (exploratory; clean 25 Hz and impaired).** Every stratum is at chance, all CIs overlapping 0.5:
- Tx side; B and L motion; S3DIS and procedural; with and without approach;
- brick, concrete and plasterboard walls;
- person perpendicular distance tertiles (1.6–4.0 m);
- Tx distance tertiles (1.5–5.7 m);
- end-stop spacing tertiles (2.0–4.0 m).

There is no subgroup in which natural side information emerges. Positive control P is 0.98–1.00 in every stratum, so the null result is not a stratum-specific learning failure.

## 5. Localization (heatmap; 540 occupied missions, 63 clusters; argmax decoding)

| run | median | within 2 m | along-route abs. error | perpendicular abs. error | gain over map-only, median (CI) |
|---|---|---|---|---|---|
| B2m_heat_maponly_dyn | 2.35 m | 41% | 1.33 m | 0.99 m | — |
| B2_heat_dyn (dedicated heatmap, CSI + map) | 2.65 m | 31% | 1.36 m | 1.41 m | −0.29 m (−0.87 to +0.11); within 2 m −0.10 (−0.18 to −0.02) |
| B0_multitask_dyn | 2.38 m | 38% | 1.34 m | 1.10 m | −0.03 m (−0.45 to +0.38) |

- **CSI does not improve 2D localization.** The dedicated heatmap network is *worse* than map-only: −0.89 m (−1.16 to −0.49) with expectation decoding, i.e. CSI adds room-specific noise.
- **Map-only is the working localizer.** It finds where hidden rooms are from the LiDAR map.
- **Metric caution.** A midpoint guess is within 2 m of **both** members of every mirror pair (separation 1.6–4.0 m). "Within 2 m" cannot show Wi-Fi localization on these data (`../e2_research/target_geometry_diagnostic.json`).

## 6. Generalization questions (Phase 5)

| question | answer |
|---|---|
| 1. Memorize observations? | yes (A1, A2) |
| 2. Unseen noise, same scenes? | **yes**, 100% (A4, A4-dyn) |
| 3. Unseen positions in familiar rooms? | **Not testable.** Each room has at most 2 mirrored positions, reused for both Tx and motions. Nothing was split by draws or windows. |
| 4. Unfamiliar room groups? | **No** for natural side (≈ 0.5); **yes** for the planted cue (0.994) |
| 5. Unseen buildings (procedural, one building per cluster)? | No for natural (0.45–0.51); yes for planted (0.99) |

**Straight-line trajectory (H8).**
- Collinear stops make left/right mirror positions equidistant from every stop; only the Tx breaks the symmetry.
- They do **not** make along-route positions ambiguous. Yet along-route side fails even noise-free.
- So H8 explains possible *perpendicular* failures but not this one.
- The non-collinear design is prepared and **not rendered**: `noncollinear_route_design.md`. Its stop spacing has been corrected to E1's actual legs of 1.0–2.0 m (end stops 2.0–4.0 m apart).

## 7. Presence (Phase 6; presence only, not localization)

Validation-calibrated per-fold thresholds (95th percentile of validation empties), actual test false-alarm rate, 540 occupied and 144 empty missions:

| model | observation | recall (CI) | actual FA (CI) | precision | F1 | AUC | recall at matched 5% FA |
|---|---|---|---|---|---|---|---|
| **B3c Wi-Fi-only presence (AM1)** | **single** | **0.946** (0.925–0.966) | **0.062** (0.026–0.106) | 0.983 | 0.964 | 0.978 | 0.941 |
| B3 presence, full inputs (AM1) | single | 0.946 (0.922–0.966) | 0.062 (0.023–0.110) | 0.983 | 0.964 | 0.978 | 0.939 |
| B3c | 8-draw mean | 0.976 | 0.090 | 0.976 | 0.976 | 0.990 | 0.972 |
| B3 | 8-draw mean | 0.980 | 0.125 | 0.967 | 0.973 | 0.989 | 0.961 |
| B0 multitask (AM1) | single | 0.846 | 0.104 | 0.968 | 0.903 | 0.916 | 0.796 |
| E1 csi_only (2 seeds, 8-draw mean) | 8-draw mean | 0.904 (0.874–0.930) | 0.083 | 0.976 | 0.938 | 0.950 | 0.870 |
| E1 main | 8-draw mean | 0.587 | 0.069 | — | — | 0.830 | 0.524 |
| *v5e (reference, max over 4 s windows)* | single | 0.846 | 0.056 | 0.983 | 0.909 | 0.939 | 0.848 |
| *v4 installed (reference)* | single | 0.709 | 0.069 | 0.975 | 0.821 | 0.875 | 0.698 |
| *v5e (reference)* | 8-draw mean | 0.885 | 0.056 | 0.984 | 0.932 | 0.953 | 0.878 |
| *v4 (reference)* | 8-draw mean | 0.848 | 0.062 | 0.981 | 0.910 | 0.930 | 0.846 |

**Paired differences, cluster CI**
- B3c single draw minus E1 csi_only (8-draw): recall **+0.043** (+0.020 to +0.068); FA −0.021 (−0.086 to +0.042).
- B3c and B3 are better than E1's Wi-Fi-only model on **one** observation than E1 was on eight.

**Breakdowns for B3c, single draw**

| split | recall | FA |
|---|---|---|
| robot-side Tx | 0.904 | 0.056 |
| human-side Tx | 0.989 | 0.069 |
| breathing-only (B) | 0.907 | — |
| breathing + shifts (L) | 0.985 | — |
| S3DIS | 0.949 | 0.042 |
| procedural | 0.945 | 0.073 |

**Averaging 8 draws is optimistic on AUC but not on calibration.**
- AUC rises from 0.978 to 0.990.
- But thresholds frozen on 8-draw validation means transfer worse: FA 0.090–0.125.
- **Single observation is the deployable number.** The E1 verdict is unchanged.

**Strongest presence model under the frozen fairness rule.** The rule: E1-fold-trained only; actual FA ≤ 0.08; highest calibrated recall; AUC as tie-break.
- **B3c and B3 tie at 0.946 / 0.062 (AUC 0.978).**
- B3c (Wi-Fi-only) is preferred: it needs no map or pose, and the extra inputs add nothing.

**v4 / v5e caveats (frozen in advance).**
- They were trained on the old box-wall simulator, including S3DIS Area_1–5 missions.
- Their procedural-room numbers are the fairer reference: v5e single 0.849 / 0.042; v4 0.714 / 0.062.
- They are references, not a head-to-head.
- **No checkpoint was installed.**

**Caveat for all presence numbers.** The simulated empty room has no non-human dynamics, so the false-alarm rates are optimistic relative to real rooms.

## 8. Explanation table (Phase 9)

| explanation | classification | evidence |
|---|---|---|
| Implementation failure | **Supported for E1, then fixed.** The representation defect stopped any weak cue being learned; the planted control proves the fixed pipeline works end to end. Axes, labels, folds and evaluation were verified. | P (E1 representation) fails; P (AM1) 0.994; audit |
| Underfitting | Contradicted | training loss near 0 (curves); A1–A4 memorize |
| Overfitting | **Supported** (environment memorization) | A1: 1.0 vs 0.61 on new draws; A2/A4: 97–100% on trained scenes vs ≈ 0.5 unseen; validation loss rises |
| Multitask interference | Contradicted for side (B1 ≈ B0 ≈ 0.5; probes ≈ 0.5). Supported for presence: multitask 0.846 vs dedicated 0.946, single draw | §4, §7 |
| Spatial information loss in preprocessing | Supported for E1's scaling (D-1, fixed). Contradicted for downsampling (C1 ≈ C2). | §3, §4 |
| ESP32 impairment limits | Contradicted as the cause of the cross-room failure; clean CSI fails too | C1, C2 vs B1 |
| Environmental generalization failure | **Supported.** Within-scene separable; unseen clusters at chance | A4-dyn, §4 |
| Receiver trajectory limits | Inconclusive. Explains perpendicular ambiguity, not this along-route null; untested without new renders | §6 |
| Insufficient dataset diversity | **Supported as a limit.** At most 2 mirrored positions per room; about 50 training clusters | audit |
| Simulator realism | **Untested, potentially decisive.** In noise-free renders the near stop is the more modulated one in only 49.6% of pairs (wood-box body, static empty rooms) | `../e1/stage1_diagnostics/side_signal.json`, `../e2_research/identifiability_diagnostic.json` |

## 9. Answers to the ten questions

1. **Can a dedicated AI model learn spatial information from our CSI?** Within a familiar scene, yes (100%). A consistent planted spatial cue: yes, and it generalizes (0.994). Natural along-route side across rooms: no.
2. **Does it survive realistic ESP32 impairment?** For familiar scenes, yes: A4-dyn 100% on unseen draws. The cross-room failure is not caused by impairment.
3. **Does it generalize across unfamiliar environments?** No for natural CSI, with clean or impaired data, at 25 or 100 Hz.
4. **Is early spatial conditioning worth investigating in E2?** Only as a cheap falsification: the E2-0 2 × 2 factorial on clean CSI, about 25 GPU min, no rendering. The current network already receives geometry and fails even noise-free. I expect a null.
5. **Non-collinear routes worth rendering?** Not yet. Gate them on (a) an arbitrary-position straight-route dataset showing any CSI gain over map-only, and (b) the real-ESP32 proximity check.
6. **Perpendicular experiment still worthwhile?** Not on the current body model and dataset. Along-route, which is not geometrically ambiguous, already fails noise-free; left/right is strictly harder for collinear stops.
7. **Should presence and localization be independent networks?** **Yes for presence**: dedicated 0.946 vs multitask 0.846 recall, single draw. For localization, separation changes nothing because there is nothing to separate.
8. **Strongest presence model under a fair comparison?** B3c, the AM1 Wi-Fi-only dedicated presence network: 94.6% recall at an actual 6.2% FA from a single observation, AUC 0.978. It is exploratory on known development data and **not installed**.
9. **Cheapest decisive experiment remaining?**
   - No GPU: the real-ESP32 proximity and within-scene check (`../e2_research/REAL_WORLD_VALIDATION.md`). It decides whether the simulator is missing a transferable cue.
   - On GPU: E2-0 (about 25 min).
10. **What evidence would justify final v6 training?**
    - Localization: a natural-CSI model beating map-only **and** shuffled CSI on 2D localization (median-error gain ≥ 0.3 m, CI lower bound > 0, with side-sensitive metrics) on an arbitrary-position dataset, confirmed on buildings rendered after a design freeze.
    - Presence alone: confirmation on fresh buildings plus real-room false-alarm data.

## 10. Not done / pending
- Impairment ablations C5–C8: precondition not met (frozen rule).
- Complex I/Q representations: pending.
- Within-room unseen positions: impossible with these data.
- B4 balanced-multitask variant: not needed, because the side null holds for the dedicated network.
- Second seeds for B2, B3 and P: not run (budget priority).

**Stopped here for your review.** Nothing installed. No Stage 2 or E2 started. Sealed sets untouched.

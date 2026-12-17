# Current architecture audit (E1 / E1.5), 14 Dec 2026

**Evidence labels**

| label | meaning |
|---|---|
| **M** | measured, with its file |
| **J** | engineering judgement |
| **H** | hypothesis |

E1.5 numbers are final (`../e1_5/evaluation.json`, 19:55). Seed 1 replicates the null: clean 0.510, impaired 0.504, shuffled control 0.496.

## 1. Data flow, with tensor shapes (`e1_train.build_model`, `e15_lab.build_net`)

```
per stop k = 1..3:  amplitude [250 t × 52 sc]  (25 Hz, 10 s; 4-packet mean of 100 Hz)
  ├─ E1 representation: log(amp / one median per window)         -> keeps static profile (±1 log) + dynamics (~0.01)
  └─ AM1 "dyn": (log amp − per-subcarrier time mean) / own noise  -> dynamics only, unit noise scale
  1×1 conv 52→48 (learned subcarrier mixing; subcarrier identity = fixed input channel)
  3 residual dilated temporal convs (k=5, d=1,2,4)  -> receptive field 29 samples = 1.16 s
  pooling over time: attention-weighted mean (48) ⊕ std (48) -> Linear 96→64      <== per-stop bottleneck: 64 numbers
GRU over the 3 stops, input per stop = [64 CSI ⊕ stop xy (2) ⊕ Tx xy (2) ⊕ t_end (1) ⊕ map embedding (32)] -> h (96)
heads: side MLP(h), presence MLP(h), heatmap conv decoder(map features at last stop ⊕ proj(h) broadcast ⊕ xy coords) -> 64×64
```

Parameters: 131,860 (25 Hz), 142,728 (100 Hz front end).

## 2. Checklist

| item | finding | evidence |
|---|---|---|
| Temporal pooling | Order-free summaries (attention mean and std) after a 1.16 s receptive field. A 3–5 s breathing cycle is seen only as local slope and overall energy, so waveform timing and phase across subcarriers are summarized away. | J (from code) |
| Subcarrier pooling | None before the 1×1 conv. 52 subcarriers become 48 learned combinations; identity is preserved as channel position. Patterns *between* subcarriers survive only through these 48 combinations. | J |
| Dimensional bottleneck | 64 numbers per stop, computed **without** knowing the stop's pose, the Tx or the other stops. | J |
| Per-window normalization (E1) | **Defect.** The static profile is about 100× larger than the dynamic signal. The network memorizes scenes and fails to learn even a planted cue: positive control P (E1 representation), folds 0–1, validation BCE rises 0.70 → 2.6. | M: `e1_5/runs/curves.jsonl`, `audit/PHASE0_AUDIT.md` |
| AM1 dynamic stream | Fixes the learner. The planted cue (1% depth, zero-mean across subcarriers) generalizes to unseen clusters: 0.994 balanced accuracy, CI 0.987–1.0 (provisional). | M: `e1_5/evaluation_partial_1927.json` |
| Static profile preservation | AM1 `dyn` discards the static profile; `both` (static + dynamic) was unstable on debug folds. The static profile is the strongest scene fingerprint: A2/A4 memorize scenes perfectly. | M (`e1_5/memorization/*.json`) |
| Dynamic profile preservation | Preserved in AM1, at unit noise scale. | M |
| Information across stops | Only three 64-d vectors reach the GRU. The P cue, a comparison of a specific pattern between s1 and s3, passed through this bottleneck at 99%. **So the bottleneck does not block an across-stop energy comparison.** | M |
| Attention behaviour | Not inspectable: E1 checkpoints were not saved, and E1.5 saves predictions only. | — |
| Geometry at each layer | Pose, Tx and time enter only at the GRU, after compression. The CSI encoder cannot condition *what it extracts* on where it is. | J |
| Presence-oriented representation | E1.5 probes: a linear probe on the dedicated side network's state gives presence AUC 0.77, and side 0.47 (provisional). A side probe on the presence network gives 0.484; on the multitask network 0.520 (CI 0.484–0.558). | M (partial) |
| Environmental memorization | Supported. A1: 100% on the fixed training draw but 61% on new noise draws of the same missions, i.e. noise memorized. A2/A4: 97–100% on trained scenes, 53–66% on unseen clusters. P with the E1 representation: memorizes rooms instead of the cue. | M |
| Compare subcarrier changes across positions | Indirect only, through the 64-d vectors. See §4: at 20 MHz bandwidth the subcarrier pattern of a human perturbation carries almost no range information (15 m range resolution). | J + physics (diagnostic) |

## 3. Failure mechanisms: what is supported vs ruled out (provisional)

| mechanism | status | evidence |
|---|---|---|
| Implementation defect (axes, labels, folds, evaluation) | **Ruled out.** | P reaches 0.994 through the same labels, folds and evaluator |
| Learner / representation defect | **Confirmed and fixed** (E1 representation → AM1) | P: E1 representation fails, `dyn` passes |
| Underfitting | Largely ruled out for the natural task. The dedicated side network trains to low loss; validation does not follow. | curves |
| Overfitting / memorization of environment | **Supported** | A1–A4; validation loss rises while training loss falls |
| Loss imbalance / checkpoint selection (E1) | Real in E1. Not the cause of the natural-signal failure: the side-only network also fails (B1_dyn 0.506). | M |
| ESP32 impairment | **Not the primary cause** of the cross-room failure. Clean 25 Hz natural CSI also fails (C2_dyn 0.474, CI 0.438–0.513). | M (provisional) |
| Downsampling 100 → 25 Hz | **Ruled out**: clean 100 Hz 0.488 vs clean 25 Hz 0.474 | M |
| Absence of a *transferable* along-route cue in this geometry and simulator | **Leading explanation** | see §4 |

## 4. Why a spatial signal can exist and still not be learnable across rooms (identifiability diagnostic)

Source: `identifiability_diagnostic.json` and the E1 diagnostic `side_signal.json`. Physics is used for diagnosis only.

**The signal exists within a scene**
- In the noiseless renders, the end-stop energy ratio differs between pair members by a median of |Δlog| = 1.05 (about 2.9×).
- So the two positions are physically distinguishable within a scene. A2 and A4 confirm a network can learn this per scene.

**What simple proximity predicts**
- A first-order single-scatter proxy predicts a member-to-member log-sensitivity gap of median 0.59.
- On that basis, stronger modulation would be expected at the nearer end stop. The nearest/farthest distance ratio is a median 1.34.

**What the simulator shows instead**
- The observed noiseless direction agrees with proximity in only **49.6%** of pairs.
- The modulation energy is set by room-specific multipath and through-wall paths, not by distance.

**What the band and antenna can and cannot resolve**
- At 20 MHz the range resolution is about 15 m.
- With one antenna there is no angle of arrival.
- The receiver therefore cannot resolve *which path* the person perturbs.

**Conclusion**
- The mapping from (CSI at 3 stops, pose, Tx, map) to side is a different function in every room.
- Learning it from about 50 training clusters, with 2 mirrored positions each, is unsupported by the data we have.
- This is an **identifiability and data-diversity limit**. It is not proof of physical impossibility: a larger, more diverse dataset, other route geometry, or a model that uses the LiDAR map to reason about propagation could change it.

**Two cautions**
1. An unsuccessful network does not prove the information is absent. The P result shows our learner *can* extract a weak cue when the cue is consistent across rooms.
2. Observable physical differences do not prove learnable cross-room localization. A2/A4 show perfect within-scene separability alongside chance cross-room performance.

## 5. Target and metric pitfalls (`target_geometry_diagnostic.json`)

**Pair geometry**
- Pair separation: median 2.22 m (1.61–3.99 m). **Every** pair has both members within 2 m of their midpoint; median midpoint error 1.11 m.
- **Within-2 m accuracy cannot show Wi-Fi localization on this dataset.** A predictor that knows the perpendicular offset but not the side scores 100% within 2 m.

**Where the people are**
- Perpendicular |y| ranges from 1.6 to 4.0 m (median 2.7 m), and people are about evenly split across both sides of the route (48% on one side).
- The LiDAR map tells a model where rooms behind walls are. Map-only already reaches 39% within 2 m (E1), against 22% for a constant training-median baseline and 3% for the route centre.

**Consequence: E2 metrics** must include:
- side-sensitive measures: pair ordering and per-pair correctness;
- gains over map-only and shuffled CSI on the same missions;
- counterfactual swaps.

## 6. What this means for the reviewer's concern

Is information discarded before the network knows where it was measured?
- **Structurally, yes.** Geometry joins only after the 64-d per-stop compression.
- **Measured consequence: not the binding constraint for E1's task.**
  - A planted across-stop cue passes through the bottleneck at 99%.
  - Clean natural CSI fails even with a side-only objective.

Early geometry conditioning could still matter in two cases:
- a cue that is consistent only *conditional on* the stop pose relative to the Tx and map;
- a 2D task where the relevant subcarrier and temporal features depend on viewpoint.

Both are hypotheses. The cheapest decisive test is in `E2_EXPERIMENT_DESIGN.md`.

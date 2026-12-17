# E2 architecture proposal (design only; nothing trained)

**Status.** 14 Dec 2026. Prepared while E1.5 was running. Nothing here has been trained or rendered.

**Principles**
- Every component is learned.
- Inputs are causal sensor data in the robot's own frame. No distances, Fresnel terms, path loss, triangulation or candidate locations are computed for the network.
- Physics stays in simulation, diagnostics and evaluation.

**Evidence labels**

| label | meaning |
|---|---|
| **M** | measured |
| **L** | literature |
| **J** | engineering judgement |
| **H** | hypothesis |

## 0. Critical framing: sophistication is not what is missing

Three provisional E1.5 measurements frame this proposal:
- A planted, room-consistent cue of person-signal size is learned and generalizes across rooms at **0.994** with the current small network, once the input representation is fixed (AM1).
- The same network trained on **clean** natural CSI fails cross-room (0.474).
- Scene-memorization tests show the natural side cue is learnable *within* scenes (A2/A4: 97–100%).

**Consequences for the design**
- The binding constraint is **whether a cue exists that transfers across rooms** for this measurement geometry and dataset. Raw network capacity is not the constraint.
- An architecture change counts only if it creates a *new* route to a transferable cue: for example, letting the network read CSI in the context of where it was measured, relative to the Tx and the LiDAR map.
- The proposal below is therefore deliberately **small** (comparable to E1's 132 k parameters). It comes with a matched late-fusion control, so any gain can be attributed.

## 1. Recommended architecture: GCT ("geometry-conditioned tokens")

```
For each stop k = 1..3 (10 s, 25 Hz, 52 subcarriers; AM1 dynamic stream):
  X_k  [250, 52]  -> 10 time patches of 1 s: [10, 25*52] -> Linear -> [10, 64]            (CSI tokens)
  + E_time(patch index, absolute elapsed time)  learned embedding [64]
  + E_geo(stop pose (x, y, cos h, sin h), Tx (x, y) in the route frame, Tx relative to stop (dx, dy)) :
        raw coordinates -> MLP 8->64->64 (learned; optional learned-frequency sinusoid
        features with TRAINABLE frequencies, no fixed physics)                              (geometry token added)
  + E_stop(k)  learned [64]
Concatenate stops: 30 tokens [30, 64]
Cross-stop Transformer: 2 layers, 4 heads, d=64, FF=128, pre-norm, dropout 0.1             (~70 k params)
  (+1 learned [CLS] token for presence/reliability)
Map: online LiDAR occupancy at the end of each stop [3, 3, 64, 64] -> small CNN (E1 MapEnc) -> F_map [16, 64, 64]
Spatial query decoder (hierarchical):
  coarse grid 16 x 16 cells (0.6 m): query_c = Linear(F_map pooled to 16x16) + E_xy(cell centre, learned MLP)
  cross-attention query_c -> 30 CSI tokens (1 layer, 4 heads) -> logit per coarse cell          (Level 2-3)
  fine 64 x 64 (0.15 m): upsample coarse attention output + F_map -> 2 conv layers -> logits     (Level 4)
Heads: presence = MLP([CLS]) (Level 1); heatmap = softmax over the 64 x 64 logits
       reliability = MLP([CLS] ⊕ heatmap entropy ⊕ peak mass) -> P(error <= 2 m)              (Level 5)
```

**Parameters (estimate).**

| part | parameters |
|---|---|
| Token projection | 1,300 × 64 ≈ 83 k |
| Geometry, time and stop embeddings | ≈ 10 k |
| Transformer | ≈ 70 k |
| Map CNN | ≈ 3 k |
| Decoders | ≈ 40 k |
| **Total** | **≈ 0.2 M** |

The token projection could be factorized: subcarriers 52 → 16 learned, then time. That gives about 0.13 M, which matches E1.

**Compute.** 30 tokens plus 256 coarse queries per mission is tiny: the step cost is about that of E1.

**Tensor shapes at the decision points**
- CSI tokens: [B, 30, 64].
- Coarse queries: [B, 256, 64].
- Fine logits: [B, 4096].

## 2. Why each part (and what it is not)

| component | mechanism it enables | evidence | risk |
|---|---|---|---|
| AM1 dynamic input | Removes the static scene fingerprint as an easy shortcut; puts the weak dynamics at unit scale | **M** (E1.5 P: 0.994 vs failure) | Discards static information that might carry position (the person's static shadowing). Test `both` again with a stability fix (§5). |
| 1 s time patches (instead of a 1.16 s receptive field plus order-free pooling) | Preserves the temporal order of breathing and leaning across the 10 s, at the token level | J | More parameters per token; modest |
| Geometry added to every token (early conditioning) | The network can learn *which* features matter given where the receiver is relative to the Tx and walls | **L** (PerceptAlign: cross-layout gains, but a confounded ablation, a fixed multi-antenna setup, 5 scenes) / **H** for us | Our geometry varies little: stops are always collinear at ±1.0–2.0 m, and Tx placements repeat. The network may simply memorize geometry → room. |
| Cross-stop attention over 30 tokens | Lets the network compare *specific moments and subcarrier mixes* between stops rather than pooled summaries | H | Breathing is not synchronized across stops (they are 14 s apart), so token-to-token comparisons across stops are of statistics, not phase. A sequential receiver is not an array. |
| Spatial query decoder (map cells attend to CSI) | Makes "where" a learned query and couples map evidence with CSI per location | J | The map prior can dominate; the map-only control is mandatory |
| Hierarchical coarse → fine | Coarse 0.6 m cells first (1–2 m goal) | J | — |
| Learned reliability | Abstention when CSI is uninformative; evaluated by risk–coverage | J | Calibration needs enough validation data |

**Explicitly excluded:**
- fixed sinusoidal "physics" encodings of distances;
- computed |Tx − Rx| or detour features;
- Fresnel masks;
- per-room calibration;
- mirror partners at inference.

Raw coordinates go in, and the network learns any relationship.

## 3. Pair-aware training (E2-E): training only, independently solvable at inference

**Hypothesis.** A2/A4 show a within-scene side difference that a network can learn. The scene fingerprint is common to both pair members, so a loss on the **difference** between members carries no reward for encoding the room.

**Loss.**
- L = BCE(side_a) + BCE(side_b) + λ · softplus(−(z_a − z_b)), where z is each member's side logit and a is the ahead member.
- An optional symmetric heatmap version uses the expected x of each member.

**Leakage controls**
- Members are never fed together: each forward pass is one mission. The pair relation exists only in the loss.
- Pair membership is never an input.
- Batches mix pairs with unpaired missions.
- Validation and test are scored per mission, exactly as before.
- Seeds and impairment draws are independent per mission (`stable_seed(key)`).

**Limitation.** It cannot create a cross-room mapping that does not exist. It can only stop the network spending capacity on the fingerprint. Cheap to test on existing data.

## 4. Environment-invariant learning: ranked for our situation

| rank | approach | evidence | cost | fits our data? | verdict |
|---|---|---|---|---|---|
| 1 | Dynamic-only representation (AM1) | **M**: decisive for the planted cue | done | yes | Keep as default |
| 2 | Pair-difference auxiliary loss (§3) | H | ≈ 5 GPU-min | yes (252 pairs) | Cheap falsifiable test |
| 3 | Static + dynamic with per-stream normalization / dropout (fixing `both`'s instability) | M (instability seen) | ≈ 5 GPU-min | yes | Tests whether static information helps or only fingerprints |
| 4 | Masked CSI reconstruction pretraining | L: +2.2 to +15.7 points with 1.3 M heterogeneous samples (UNSW); RuView: no measured downstream gain; pose-contrastive −2.3 | high data need | **no**: 684 missions | Not justified now |
| 5 | Room-adversarial (DANN) | L/M: ≈ 0 in RuView | moderate | yes | Risks erasing position along with the room. Low priority. |
| 6 | Cross-room contrastive (same person position, different rooms) | none | — | no matched positions across rooms | Not possible without new data |

**Would removing environment information remove spatial information?**
- Yes, partly. The person's position only matters *through* the room's propagation.
- A fully room-invariant representation would also be position-blind, except for the room-independent part, such as near-versus-far modulation strength.
- The provisional E1.5 diagnostic shows that room-independent part is not visible in this simulator: proximity explains the energy asymmetry in only 49.6% of pairs.
- So invariance methods are expected to help only if such a component exists. E1.5 suggests it does not for along-route side.

## 5. Geometry and frame assumptions
- **Frame.** Route frame at the centre stop c, x along travel, y to the left; the same as E1. In deployment it comes from the robot's SLAM pose.
- **Tx position.** Assumed known in the map frame. The simulation has no error. **E2 must add training-time noise** (σ = 0.3 m) and test at σ = 0, 0.3 and 1.0 m. PerceptAlign reports that its benefit degrades towards baseline at σ ≈ 1 m.
- **Robot pose.** SLAM drift is ignored in simulation. Add σ = 0.05 m and 2° per stop in training and evaluation.
- **Heading.** Constant on a straight route, so it carries no information in E1 data. It becomes informative only with non-collinear routes.

## 6. Matched controls (same architecture, inputs changed)

| control | inputs | role |
|---|---|---|
| map-only | CSI = constant | Map prior |
| geometry-only | CSI and map removed | Pose and Tx prior |
| CSI-only | map and geometry removed | Raw CSI content |
| shuffled CSI | CSI from another cluster, occupancy-matched | Isolates CSI–context association |
| shuffled pose | pose and Tx from another cluster, occupancy-matched | Isolates pose use |
| **late fusion** | same tokens and Transformer, geometry added **after** pooling (to [CLS]) | **The key control for early conditioning.** Same parameter count ± 2%. |
| planted positive control | §E2 design | Learner sanity |
| planted **geometry-conditional** control | cue at the stop *nearer to the Tx* when the person is ahead, otherwise at the farther one (a geometry × CSI interaction) | Tests whether early conditioning learns interactions better than late fusion |

## 7. Cost summary

| item | GPU | rendering |
|---|---|---|
| GCT + late fusion + controls on existing E1 data (side task), 1 seed, 5 folds | ≈ 15–20 min | none |
| Same at 2 seeds, plus pair loss and `both` | ≈ 35–45 min | none |
| 2D localization needs **new positions** (see the experiment design) | ≈ 30 min training | 3–13 GPU h rendering |

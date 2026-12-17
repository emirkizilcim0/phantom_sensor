# E2 decision report (research proposal; nothing launched)

14 Dec 2026, written after the E1.5 matrix finished.

**Inputs**
- `../e1_5/E1_5_DECISION_REPORT.md`
- `../e1_5/evaluation.json`
- the other files in this folder

**Evidence labels**

| label | meaning |
|---|---|
| **M** | measured (simulation unless stated) |
| **L** | literature |
| **J** | engineering judgement |
| **H** | hypothesis |

## Executive summary

1. **Was spatial information being discarded before the network could learn it? Yes, but not in the way suspected, and it is fixed.**
   - E1's input scaling left the person's dynamic signal about 100× smaller than the static room profile. The network memorized rooms and could not even learn a planted cue.
   - With a self-normalized dynamic input (AM1), the same small network learns that cue and carries it to unseen rooms at **0.994** (M).
   - The late, compressed geometry path is *not* what blocked it: the planted cue requires comparing stops and passed straight through.
2. **Natural along-route side information does not transfer across rooms in this dataset, even with perfect (noise-free) CSI.**

   | condition | side accuracy |
   |---|---|
   | clean 25 Hz | 0.474 |
   | clean 100 Hz | 0.488 |
   | ESP32-impaired | 0.506 |
   | shuffled CSI | 0.510 |

   - Within a scene, the two positions are separable: 97–100% under new noise (M).
   - This is **Scenario C**: an identifiability and diversity limit of the current measurement set, not an ESP32 limit and not a capacity limit.
3. **RuView offers no evidence for reference-free absolute localization.**
   - Its zero-shot cross-environment pose result is 10.6%, against 82.69% on a random split.
   - The only borrowable idea is PerceptAlign-style early geometry tokens. That evidence comes from multi-receiver, multi-antenna, calibrated setups, so for us it is a hypothesis (L/H).
4. **Presence is now strong and honestly measured.** This is presence, not localization.
   - A dedicated Wi-Fi-only presence network (AM1) reaches **94.6% recall at an actual 6.2% false-alarm rate on a single observation** (AUC 0.978), across unseen clusters.
   - Under the same rule: E1's Wi-Fi-only model scored 90.4% at 8.3% (using 8 observations), v5e 84.6% at 5.6%, and v4 70.9% at 6.9% (both single observation) (M).
   - Caveat: the simulated empty room is perfectly static, which flatters false alarms.

## Answers to your seven questions

**1. Are we discarding useful spatial information before the network can learn it?**
- We were discarding *learnability*. The scaling buried the dynamics; this is fixed (M).
- We are still structurally compressing each 10 s stop to 64 numbers before geometry enters (J).
- The measured consequence for E1's binary task is nil: a planted across-stop cue passes at 99%. Clean natural CSI fails with a side-only objective too.
- Unresolved: whether richer tokens matter for **2D** tasks (H).

**2. Could early geometry-conditioned learning improve cross-room localization?**
- Possibly, only if a cue exists that is consistent **conditional on geometry**: for example, a Tx-relative modulation pattern that a network can learn to read once it knows where the receiver is (H).
- Current evidence is against a large effect on this dataset:
  - the late-fusion GRU already receives the same geometry;
  - noise-free CSI fails;
  - the proximity relation that geometry could exploit is absent in these renders (49.6%).
- Expected effect (J): small. **Cheap to falsify**: the E2-0 2 × 2 factorial, about 25 GPU min, no rendering.

**3. Could cross-stop attention extract relationships the GRU misses?**
- Same answer. It allows comparing specific moments and subcarrier mixes across stops.
- But the stops are about 14 s apart, so there is no phase coherence: a sequential single receiver is not an array (J).
- Tested within the same factorial.

**4. Can we borrow anything genuinely useful from RuView?**
- Yes:
  - leakage discipline (their own random-split vs zero-shot gap; the RePos withdrawal);
  - the PerceptAlign geometry-token *hypothesis*;
  - small Transformer-over-time encoders with attention pooling, as an option.
- No:
  - per-room LoRA or labelled calibration;
  - camera supervision;
  - multi-antenna inputs;
  - deterministic layout features;
  - adversarial domain training (measured about 0 in RuView);
  - large self-supervised pretraining (needs about 1.3 M heterogeneous samples for modest gains; RuView's own pose-contrastive pretraining was negative).

**5. Is 1–2 m reference-free localization realistic with the current measurements?**
- **Not demonstrated, and not testable on the current dataset** (J/M):
  - Each room has at most 2 mirrored positions.
  - A midpoint guess is within 2 m of 100% of mirror-pair targets.
  - Map-only already places people 2.35 m (median) from the truth, because the LiDAR map reveals where rooms are.
  - The dedicated heatmap network with CSI is *worse* than map-only (2.65 m vs 2.35 m median).
- Achieving Wi-Fi-attributable 1–2 m localization needs:
  - (a) data with diverse positions per room;
  - (b) a measurement geometry or body model in which the person's position changes the CSI consistently across rooms;
  - (c) evidence that real hardware shows such consistency.
- **I would not promise 1–2 m for a never-seen person behind a wall from one single-antenna link.** No primary literature shows it, and our simulation does not support it yet.

**6. Smallest decisive experiment separating a learning limit from a sensing limit?**
- **Already done in E1.5:**
  - planted cue learned and generalized (0.994): not a learning limit for consistent cues;
  - clean natural CSI at 25 and 100 Hz fails cross-room, while within-scene separability is 97–100%: a sensing / identifiability limit for transferable along-route cues.
- The **remaining** cheap check is architectural: E2-0 (about 25 GPU min), clean CSI, 2 × 2 (early vs late geometry × pooled vs tokens), plus a planted geometry-conditional control.
- If all four are null on clean CSI, the conclusion holds for the architecture family as well.

**7. What would I implement next?** See the ranked list below. In short:
1. Lock in the presence result honestly.
2. Run the 25-minute factorial to close the architecture question.
3. Run the real-ESP32 proximity check, which decides whether the simulator is missing a transferable cue.
4. Only then render a small arbitrary-position dataset for true 2D localization, followed by non-collinear routes if the straight-route result justifies them.

## Ranked opportunities

| rank | action | mechanism | evidence | constraints OK | data | render | GPU | difficulty | falsifiable test | confidence |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **Real-ESP32 proximity and within-scene check** (`REAL_WORLD_VALIDATION.md`) | Decides sim-to-real: is there a proximity-consistent cue the simulator lacks? | H10 untested; the simulator's wood box is weakly scattering | yes | new real recordings | no | 0 | medium (logistics) | Real near-stop dominance fraction CI excludes 0.5 | high value |
| 2 | **E2-0 factorial on clean CSI** (early geometry × tokens) | Tests whether architecture opens a transferable cue | L (PerceptAlign, confounded), H | yes | existing | no | ≈ 25 min | low–medium | `E2_EXPERIMENT_DESIGN.md` §4 rules | 70% that it is null (J) |
| 3 | **Arbitrary-position 2D dataset** (straight route; ≥ 60 clusters × 8 positions; realistic body) | Makes 2D localization measurable without the midpoint trap | M (current data cannot test 2D) | yes | new | **yes**, ≈ 4 GPU-h | ≈ 30 min | medium | Gain over map-only ≥ 0.3 m, CI > 0 | medium |
| 4 | **Non-collinear routes** (L / triangle, same positions) | Breaks the left/right mirror symmetry of collinear stops; more viewpoints | J (geometry); no direct evidence | yes | new | yes, ≈ 8 GPU-h more | ≈ 45 min | medium | Paired gain vs straight route | medium-low; gate on rank 3 |
| 5 | Pair-difference auxiliary loss | Removes the reward for encoding the room | H; A2/A4 show within-scene learnability | yes (training only) | existing | no | ≈ 5 min | low | Clean side accuracy ≥ 0.60 | low |
| 6 | Presence: lock in AM1 dedicated presence as the research baseline (no install) | — | M | yes | existing | no | 0 | low | Real-data false alarms (rank 1 recordings) | high |
| 7 | Masked / contrastive pretraining | Representation from more data | L: modest gains at 1.3 M samples | yes | insufficient | — | high | high | — | low; not now |
| 8 | Domain-adversarial training | Remove the room | M (RuView ≈ 0); may remove position | yes | existing | no | ≈ 5 min | low | — | low |

## Scientific risks
- **Development data reuse.** E1 missions have been examined by three studies. Every E2 result on them is exploratory. Confirmation must use buildings rendered after an E2 freeze, or the sealed sets under separate authorization.
- **Simulator body model.** A wood box, transparent when still. If real people scatter more strongly and more consistently, the simulation **under-states** the achievable localization. If they scatter less, it over-states it.
- **Static empty rooms.** The simulator has no non-human motion, so presence false alarms are optimistic.
- **Map priors.** Any 2D gain must beat map-only. On current data the map is the only working localizer.
- **Selection bias** in the presence comparison: v4 and v5e may have seen the S3DIS areas (old simulator). Their procedural-room numbers are the fairer reference.

## GPU and rendering estimate

| path | GPU | rendering |
|---|---|---|
| E2-0 (no rendering) | ≈ 25–45 min | 0 |
| E2-1 straight, arbitrary positions | ≈ 30 min | ≈ 4 h |
| E2-1 + non-collinear | ≈ 45 min | ≈ +8 h |

## Recommended next action (awaiting your approval)

1. Approve **E2-0** (≈ 25 GPU min, existing data) and the **real-ESP32 recording protocol** (no GPU). Run them in parallel.
2. Decide on rendering E2-1 only after both report. If E2-0 is null **and** the real data show no proximity-consistent cue, the defensible capstone result is:
   - strong, honestly evaluated reference-free **presence**;
   - a rigorous demonstration of **why** one-link localization of never-seen people does not transfer across rooms;
   - the measurements (more antennas, wider bandwidth or a second link) that would be needed.
3. Nothing has been launched. No E2 code has been written beyond these documents.

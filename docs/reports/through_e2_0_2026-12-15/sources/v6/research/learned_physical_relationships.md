# V6 — learning the physical relationship between human location and CSI (13 Dec 2026)

This is a research and planning report only. It needed no GPU time, and nothing was trained. It is written against
the Phase 1–3 simulator findings ([phase 1](../phase1_geometry_audit/report.md),
[phase 2](../phase2_simulator/report.md), [phase 3](../phase3_observability/report.md)).

Constraints kept throughout:
* one transmitter;
* one single-antenna ESP32 receiver on the robot;
* 20 MHz (52 subcarriers; HT40 gives 114);
* random per-packet common phase and phase slope;
* no empty-room reference, floor plan or calibration at deployment;
* every sensing and localization decision must be learned.

## 0. Bottom line
1. **The direction is sound, with one hard limit.** A network can learn the location→CSI relationship without
   formulas only if the relationship survives the hardware.
   * With one antenna and 20 MHz, **angle of arrival is unavailable, and time of flight resolves about 15 m**, which
     is useless indoors. Absolute phase is not coherent across packets, let alone across listening stops.
   * What survives is **the frequency-selective amplitude pattern** (and the redundant relative phase across
     subcarriers), and **how a breathing or moving person modulates it over time**.
   * Above all, it is **how that modulation changes as the robot moves**. The last is the only plausible carrier of
     position information for a stationary hidden person.
2. **The previous negative localization results were measured on a simulator that, for weak links, sent no path
   through the person at all.** Phase 1: 6/6 weak links had zero touching paths; the person was a transparent wood
   box.
   * Those results remain true *of that data*, but they cannot tell us whether the corrected physics is learnable.
   * Separately, the v4 encoder discarded the static frequency profile and compressed to 8 presence-trained
     dimensions before FiLM saw anything (§3).
   * **Both explanations are real. Neither is proven to be *the* cause.**
3. **Recommended next step:** one small, controlled learnability experiment on the corrected simulator (E1, §8)
   before any new architecture work. If a small shared encoder with a three-stop GRU cannot beat map-only and
   shuffled-CSI controls on matched left/right pairs across held-out rooms, no conditioning or contrastive trick
   will rescue it.

## 1. Are the proposed approaches scientifically sound?
| Direction | Sound? | Why / main risk |
|---|---|---|
| A. Early geometry conditioning (FiLM on intermediate or subcarrier features, cross-attention) | **Yes, conditionally** | Physically motivated: the same CSI change means different things for different Tx/Rx/map geometry. Risk: the conditioning adds capacity and lets the network learn map priors. Needs a capacity-matched unconditioned control and a pose-shuffled control. |
| B. Spatial contrastive / metric learning | **Partly** | Invariance to ESP32 noise and to breathing seed (pairs A, B) is safe and useful. Invariance across receiver positions (D) or across rooms (E) is **wrong**: it erases the cue we need. Hard negatives (G) are useful only once there is signal. Most useful as an auxiliary loss, not a separate method. |
| C. End-to-end spatial supervision | **Yes, the most important** | Presence training rewards position-*invariant* features (any person anywhere → 1). A localization objective is the only thing that forces position-specific features to survive. Directly testable with a probe (E3). |
| D. Learned multi-position relationships | **Yes, the core of the project** | The only route to localization with one antenna. Must use per-stop amplitude and modulation statistics, never cross-stop phase. Must know the time between stops (the person may move). |
| E. Learned forward / inverse (candidate compatibility) | **Sound but exploratory** | A neural ratio or compatibility scorer over candidate cells is the principled form of the heatmap head. It handles ambiguity better than coordinate regression. A full generative forward model of CSI from a *partial* online map is likely data-hungry and won't generalize to unseen rooms at our data scale. |

**Rejected outright:**
* synthetic-aperture or phase-coherent multi-stop processing (no phase coherence);
* AoA/ToF-based learning targets (not observable with this hardware);
* any feature computed from Fresnel zones, distance to the link, or detour length (forbidden; also the inherited v4
  detour supervision);
* "physics layers with learnable α/β".

## 2. Physical variables that learned features could represent with our hardware
| Physical quantity | Observable with 1 Tx, 1 ESP32 antenna, 20 MHz? | What a network could learn instead |
|---|---|---|
| Angle of arrival | **No** (one antenna) | – |
| Time of flight / range | **No** at 15 m resolution | – |
| Path-delay *differences* (multipath structure) | Partly: they set the ripple of amplitude across subcarriers (52 × 312.5 kHz) | Subcarrier-pattern features (convolution across subcarriers) |
| Body shadowing / scattering of specific paths | Yes, as changes in that ripple | Same, plus temporal change |
| Breathing / micro-motion | Yes, slow amplitude modulation (0.2–1.5 Hz) | Temporal encoder; modulation depth per subcarrier |
| Doppler of a walking person | Yes, as faster modulation; mixed with the robot's own motion while driving | Temporal encoder at stops; condition on robot speed |
| Absolute phase | **No** (random common phase per packet, slope SD 0.0037 rad/subcarrier) | – |
| Relative phase across subcarriers | Weakly. Our complex-CSI study found it largely redundant with amplitude | Optional complex branch, tested only as an ablation |
| **How the person-induced modulation changes between receiver positions** | **Yes**, and it is the most promising spatial cue | Shared per-stop encoder → evidence accumulation conditioned on the robot pose, Tx position and online map |

Claims of correspondence: none. A learned feature may *behave like* a modulation-depth or shadowing indicator. We
will not call it one unless a probe shows it, for example linear decodability of the simulator's ground-truth path
count touching the person, measured on held-out rooms.

## 3. Information that previous architectures may have discarded
From the code (`models/csi_presence_free.py`, `models/adaptive_nets.py`):
1. **Static frequency profile removed by design.** `_normalised` subtracts each subcarrier's time mean (line 67).
   The static frequency-selective profile, which is the static multipath signature, never reaches the network. A
   stationary person's shadowing shows up mostly there. (Without an empty reference it is confounded with the
   room, but *across stops* its changes are informative.)
2. **Normalized by the window's own noise** (line 68). The modulation is kept relative to noise. The absolute
   received level is lost; the AGC removes much of it anyway.
3. **Amplitude only.** Phase is dropped. That is fine per the complex-CSI study, but untested on the corrected
   simulator.
4. **Compression to an 8-dimensional embedding**, by pooling over time (mean, max, std), trained for presence and,
   in v4, **detour supervision** (forbidden in the strict candidate). Presence training actively rewards position
   invariance.
5. **FiLM was applied only to that 8-dimensional output** (F1). F2 (intermediate temporal features) and F3
   (subcarrier tokens) were never implemented. The FiLM negative is therefore uninformative about early
   conditioning.
6. **The simulator.** Through-wall paths were double-attenuated and depth-starved, and the person cast no shadow.
   On weak links the information was not in the data at all.

## 4. Already tested (and on what data)
| Idea | Result | Data / caveat |
|---|---|---|
| Late FiLM on the frozen v4 embedding | no benefit | old simulator; 8-d presence embedding |
| Complex CSI vs amplitude | phase mostly redundant; controlled left/right at chance (0.50 vs shuffled 0.51) | old simulator |
| Multi-frequency (channels 1/6/11, HT40) | at chance for side and presence | old simulator |
| Three-stop learned localization | 50.7%, failed | old simulator |
| Three stops for **presence** | AUC 0.699 vs 0.623 standing still, at equal time | old simulator; presence, not localization |
| Learned evidence accumulator (GRU) | F1 0.732 vs averaging 0.721 vs single stop 0.666 | old simulator; presence |
| HALOC localization | confounded: one monotonic walk, R² 0.99 with time | real; unusable for spatial claims |
| Within-scene left/right separability (d′) | one stop 0.43 → three different stops best-of-3 0.63 | old simulator; diagnostic, not learning |

## 5. Not yet explored
* early (F2/F3) conditioning;
* cross-attention between geometry tokens and CSI tokens;
* any **localization-first** encoder trained from scratch on raw amplitude without time-mean removal;
* contrastive auxiliaries;
* candidate-compatibility (ratio) scoring;
* every learned model on the **corrected** simulator.

## 6. Literature, with hardware compatibility
Facts are from the papers' own pages. "Not stated" means not given in what was read: abstract, or the first pages
for Widar2.0 and FullBreathe.

| Paper | Tx × Rx (antennas) | Device-free | Target | Behind a wall | Unseen environments | Method | Transfer to us |
|---|---|---|---|---|---|---|---|
| [Widar2.0, Qian et al., MobiSys 2018](https://tns.thss.tsinghua.edu.cn/~qiankun/files/MobiSys18_Widar2.0_paper.pdf) | 1 AP (1 antenna) × 1 laptop (3 antennas), Intel 5300 | yes | walking | no (tracks the reflection path) | 3 indoor scenarios | **model-based** joint AoA/ToF/Doppler; phase cleaned by conjugate multiplication **between Rx antennas**; 0.75 m median in 6 × 5 m | Concept only. "One link" ≠ one antenna. Needs 3 antennas and a moving person. AoA and conjugate multiplication are impossible on one ESP32 antenna. |
| [WiDFS, Wang et al., arXiv 2109.06006](https://arxiv.org/abs/2109.06006) | 1 (1 antenna) × 1 (3 antennas), COTS | yes | tracking (motion) | not stated | not stated | model-based Doppler/AoA; hardware calibration; 72 cm median | No (antennas, calibration, motion). |
| [WiDFS 3.0 / SISO bistatic, arXiv 2508.12614](https://arxiv.org/abs/2508.12614) | 1 × 1, **single antenna each** | not stated | single and multiple targets | not stated | not stated | model-based delay/Doppler + a compact learned network; random phase removed by self-referencing cross-correlation | **The closest hardware match.** Shows that SISO sensing needs a phase-sanitizing step. For us that step would have to be learned or used only as a non-deciding preprocessing step; needs a ruling. |
| [FullBreathe, Zeng et al., IMWUT 2018](https://www-public.imtbs-tsp.eu/~zhang_da/pub/FullBreathe.pdf) | one transceiver pair | yes | stationary, breathing | not stated in the pages read | not stated | Fresnel-model-based; amplitude and phase are complementary, removing breathing "blind spots" | The physical insight (blind spots, amplitude/phase complementarity) is a **diagnostic** reason to keep a complex branch as an ablation. The Fresnel model itself is forbidden as a feature. |
| [Macedo et al., Future Internet 17(9):395, 2025](https://www.mdpi.com/1999-5903/17/9/395) | 1 AP × 3–4 ESP32-WROOM (1 antenna each), 2.4 GHz, 20 MHz | yes | static (≈ 5 min per cell) | not stated | **no** (one lab; same-room train/test) | learned (random forest) on grid cells; uses empty-room data for mean subtraction; ≈ 82% over 43 cells | Hardware matches, but it uses several fixed receivers, the same room and an empty-room reference — all three excluded for us. The accuracy does not transfer. |
| [Strohmayer & Kampel, arXiv 2401.01388](https://arxiv.org/abs/2401.01388) and the HALOC dataset ([Zenodo](https://zenodo.org/records/10715595)) | ESP32-S3 with directional antennas | yes | activities (HAR) | **yes**, 18 m across five rooms | single office | learned (EfficientNetV2); 92% through-wall activity recognition | Real evidence that ESP32 CSI carries through-wall *activity and presence* information. Not localization; HALOC's localization labels are time-confounded (our audit). |
| [Passive channel charting, Euchner et al., arXiv 2504.09924](https://arxiv.org/abs/2504.09924) | several static ESPARGOS **arrays** | yes (passive target) | moving | not stated | not stated | learned (channel charting) | The idea (learn a CSI→space chart with self-supervision) transfers. The arrays don't. Our robot's moving receiver is a weak substitute for spatial diversity. |
| [MC-CLE, Lei et al., arXiv 2509.25719](https://arxiv.org/abs/2509.25719) | simulated multi-antenna receiver | device localization (transmitter) | – | LoS simulation | not stated | **learned candidate-likelihood scoring** of the true vs candidate locations | Directly supports direction E's form: score (observation, candidate) pairs, giving a full posterior. Device ≠ device-free. |
| [RayLoc, Han et al., arXiv 2501.17881](https://arxiv.org/abs/2501.17881) | not stated | not stated | – | not stated | claims generalization | **model-based** inverse differentiable ray tracing | Forbidden at inference under our rules. Useful only as a simulation tool. |
| [NeRF², Zhao et al., arXiv 2305.06118](https://arxiv.org/abs/2305.06118) | – | – | – | – | **scene-specific** | learned forward radio field | A learned forward model per scene. It does not generalize to unseen buildings, which is our requirement. |
| [Wi-Fi sensing generalizability survey, arXiv 2503.08008](https://arxiv.org/abs/2503.08008) | – | – | – | – | – | survey | Names sim-to-real and cross-environment generalization as open problems; supports keeping leave-building-out evaluation central. |

No paper found does *device-free localization of a stationary person behind a wall from a single-antenna mobile
receiver in unseen buildings without a reference*. That combination is either novel or very hard; probably both.

## 7. Ranking (1 = worst, 5 = best; my judgement, to be revised by evidence)
| Approach | Localization benefit | Presence benefit | Physical plausibility | Generalization | Compliance | Novelty | Data needs (5 = little) | Compute (5 = cheap) | Ease (5 = easy) |
|---|---|---|---|---|---|---|---|---|---|
| C. Localization-first encoder (raw amplitude, no time-mean removal) | 4 | 2 | 4 | 3 | 5 | 3 | 3 | 4 | 4 |
| D. Shared per-stop encoder + pose-conditioned GRU/attention over stops | **5** | 4 | 5 | 3 | 5 | 4 | 3 | 4 | 4 |
| A. Early FiLM / cross-attention (F2/F3) | 3 | 2 | 4 | 3 | 5 | 3 | 3 | 4 | 3 |
| B. Contrastive auxiliary (noise and breathing invariance only) | 2 | 3 | 3 | 4 | 5 | 2 | 4 | 4 | 4 |
| E. Candidate-compatibility (neural ratio) heatmap | 3 | 1 | 4 | 3 | 5 | 4 | 3 | 3 | 3 |
| E'. Full generative forward model from a partial map | 2 | 1 | 4 | 1 | 5 | 5 | 1 | 1 | 1 |
| Hypernetworks / dynamic filters | 2 | 1 | 3 | 2 | 5 | 4 | 2 | 3 | 2 |

## 8. Smallest experiment that could disprove each hypothesis
* **H-learnable** (corrected physics → learnable spatial evidence across rooms). **E1:** matched left/right pairs,
  three stops. Small shared CNN + GRU vs controls (map-only, robot/Tx geometry only, shuffled CSI, shuffled poses,
  pair-swapped CSI). Leave-room-overlap-group-out, with a paired bootstrap. Disproved if the confidence interval
  over the strongest control includes 0.
* **H-early** (early conditioning beats late or none at matched capacity). **E2:** on E1's data, the same encoder
  with (i) no conditioning but parameter-matched, (ii) late FiLM, (iii) intermediate FiLM, (iv) subcarrier-token
  cross-attention. Plus a pose-shuffled control for each. Disproved if (iii)/(iv) ≤ (i) + 2 points, or if the gain
  survives pose shuffling (that would be capacity, not geometry).
* **H-presence-discards** (presence training removes position information). **E3:** linear probe of left/right
  and of the cell, on held-out rooms, from (a) a presence-trained encoder, (b) a localization-trained one, (c) a
  jointly trained one, (d) a random-init frozen one. Disproved if (a) ≥ (b).
* **H-contrastive.** As E1, with / without the noise and breathing invariance auxiliary. Disproved if ≤ +2 points
  or if it hurts left/right.
* **H-multiposition.** One stop vs three repeats at one stop vs three different stops, at an equal packet budget.
  Disproved if three different stops ≤ three repeats.
* **H-compatibility.** Candidate scorer vs direct heatmap head at equal parameters. Disproved if no gain on
  within-2 m and calibration.
* **H-simulator** (the corrected simulator, not capacity, is what matters). E1 trained and tested on the old vs the
  corrected render of the *same* scenarios. Disproved if both are equal.

## 9. Proposed Phase 4 matrix (FUTURE — needs your approval)
* **Data, all development rooms only:**
  * 24 rooms × 2 Tx positions × 8 hidden positions (4 matched left/right pairs, near/far, verified never seen by
    any LiDAR scan) × 3 stops × 10 s;
  * plus 3 empty scenes per room and Tx;
  * stationary, breathing-only and with-lean motion separately;
  * several ESP32 noise draws per render (CPU).
* **Models:** L0–L8 as in your brief. L4/L5 complex only as an ablation; L9 multi-frequency only if E1 is positive.
* **Splits:** room-overlap groups for development; buildings for the final check (Area_6 / Proc_49–56 stay
  sealed).
* **Metrics:**
  * balanced left/right;
  * correct room;
  * median and P90 error;
  * within 1 / 2 m;
  * localization conditional on occupancy;
  * empty-room false localization;
  * presence recall at 5% false alarms.
* **Budgets:** equal packets; elapsed time including driving reported separately.

## 10. Recommended v6 architecture (conditional on E1–E3)
**Raw ESP32 amplitude** [stops × 400 packets × 52 subcarriers]. Complex I/Q only if its ablation wins.
* **No time-mean removal.** Per-window robust scaling only, so the static profile and the modulation are both kept.
  This is a learned-input choice, not a feature formula.
* **Per-stop encoder.** A subcarrier convolution plus a multi-scale temporal convolution, then a small attention
  pooling over time. The encoder is shared across stops (Siamese).
* **Early conditioning, only if E2 supports it.** FiLM on intermediate features from a context vector: raw robot
  pose, Tx position, time since the previous stop, robot speed, ESP32 quality indicators.
* **Online-map encoder.** A causal LiDAR occupancy patch in the robot's frame.
* **Accumulation.** A GRU (or a small causal Transformer, chosen by ablation) over stops. Input: [stop embedding ‖
  pose ‖ map embedding].
* **Heads:**
  * presence;
  * a spatial heatmap over map cells from candidate-conditioned scoring;
  * abstention / uncertainty.
* **Training.** Localization loss on ground-truth coordinates (cell cross-entropy) + presence BCE + optional noise
  and breathing invariance auxiliary. No detour or other formula supervision. Random init.

The active listening policy comes only after E1 is positive.

## 11. Three levels of evidence (current state)
| Level | Presence | Position |
|---|---|---|
| Physically observable (simulator, paths touch the person) | Corrected simulator: 12/12 links, 1/60 windows unobservable (E). Old simulator: 5/12 links | Corrected: left/right differences exceed same-position ray-seed variability in 52/60 windows |
| Statistically distinguishable within one scene (after ESP32 impairments) | – | Corrected: d′ > 1 in 58/60 windows; one position already separates 11/12 pairs (old: 0.43), so extra positions add nothing *within a scene*. Old: 34/60 |
| Learned generalization across rooms | Old simulator: weak (AUC ≈ 0.62–0.72) | **Untested on the corrected simulator**; old: chance |
| Across independent buildings | untested | untested |
| Real world | 3DO / HALOC presence only; no through-wall localization data | **none** |

d′ is a diagnostic, not localization accuracy: it compares one specific left/right pair within one scene.

## 12. The three highest-value experiments
Times use the corrected simulator's measured render costs (Phase 3 §6). The recommended pilot is E at 500k with
0.25 s segments on all 24 rooms, plus G at 1M and the old box walls on one third of the rooms.

| # | Experiment | Rendering | Training | What it decides |
|---|---|---|---|---|
| E1 | Learnability of reference-free multi-stop spatial evidence (3-stop shared encoder + GRU vs the five controls) | ≈ 1,300 ten-second observations: **≈ 5–9 GPU h** for the pilot above | ≈ 0.5 GPU h (small nets, 5 folds × 2 seeds) | whether localization is worth pursuing at all |
| E2 | Early vs late vs no conditioning at matched capacity, with pose-shuffle controls | reuses E1 | ≈ 1 GPU h | whether context conditioning is real geometry or capacity |
| E3 | Presence-trained vs localization-trained vs joint encoders (linear probes on held-out rooms) | reuses E1 | ≈ 0.5 GPU h | whether presence pretraining discards position |

Total ≈ 7–11 GPU h. All of it waits for your approval after Phase 3.

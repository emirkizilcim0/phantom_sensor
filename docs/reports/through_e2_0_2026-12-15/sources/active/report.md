# Learned active Wi-Fi sensing and temporal evidence accumulation — audit, prototypes, plan

13 December 2026. CPU-only work while the complex-CSI / multi-frequency renders run (8 of 12 complex rooms rendered
at 15:17). **Nothing trained beyond CPU feasibility tests, nothing installed, no existing result overwritten.**
Rules written before results: [rules.txt](rules.txt). The localization decision stays open.

## 1. Why the previous listening experiment failed — measured

### 1.1 Implementation problems (all reproduced; `slam_out/listening/audit.json`)
| Problem | Development tuning (3 × 12 missions) | Test (180 missions) |
|---|---|---|
| Executed straight lines through occupied cells | 8 of 97 drives (review: 7 of 66) | **40 of 392**: measured IG 15/85, binary IG 14/93, random 11/106, patrol 0/108 |
| Below the 0.25 m clearance | 22 | 103 |
| Charged length vs real collision-free path | median 6 % short | 5 % short; 7 missions > 60 s with true paths |
| Person seen by LiDAR (every 5.5 Hz scan, with micro-motion) | 6 of 24 occupied | **33 of 120**: measured IG **14/24**, binary IG 12/24, random 7/24, patrol 0/24, stay 0/24 |
| Reachability | built from the TRUE map's clearance ∩ seen cells (privileged) | same |
| LiDAR in the original | start + every 0.5 m of driving, person frozen | — |

Consequences: the "IG" policies partly succeeded by driving through walls until the person became LiDAR-visible
(binary IG: 5/12 detections when visible, **0/12** when never visible); the comparison was neither fair nor "never seen".

### 1.2 The decisive limitation: the observations
On the 7 scenarios where the person stayed unseen under **every** policy (matched set):
* listen-level AUC of v5e's P(person), never-seen occupied vs empty: **0.467** (chance); "yes" rate 2.7 % vs 4.0 %;
* mission-level mean / max of the raw Wi-Fi P: AUC 0.31–0.60 for every policy.
So for genuinely never-seen people in these runs **the Wi-Fi observations carried essentially no presence evidence**;
accumulation, thresholds and policy cannot recover what is not in the inputs. Two contributing causes found:
* **v5e is weaker than v4 on hidden people** in these controlled scenarios (200k-ray renders, dev rooms, one 10 s
  observation): AUC **0.526 vs 0.623** (48 vs 48; ±~0.1). v5e was accepted on real data and simulated unseen rooms, not on
  hidden people.
* the runs rendered with **100k rays** (training data: 200k) — untested hypothesis (needs rendering).

### 1.3 Evidence accumulation (the review's numbers reproduced exactly)
Measured IG: 24 occupied, 8 with a positive observation, 5 reached 0.8, 4 ended above it (test_05: 0.362 → 0.833 →
0.765). Accumulation losses are real but small (1 reversal of 5); the binary yes/no conversion discards information but the
continuous P is itself uninformative on the never-seen set. **Ranking of causes: Wi-Fi observations ≫ policy
implementation (walls, visibility) > accumulation / threshold.**

### 1.4 Independence of test rooms (`slam_out/strict/overlap_audit.json`)
* Sealed three-stop test: **4 of 12 rooms (Area 3) lie > 50 % inside training/validation windows** (e.g. test_05 inside
  `multi_tr13`); the 12 rooms form only **6 independent units**. Area 3 is in the training lineage. The sealed result stands
  as recorded but is single-area (Area 6) + in-lineage (Area 3) evidence, not multi-building generalisation.
* Older "unseen room" test missions: 11 of 47 overlap step-2 training windows (Area 1).
* Buildings outside the training lineage: **Area 6 and Proc_49–56**. New confirmation set (untouched):
  `slam_out/strict/never_seen_missions.json` — **14 missions in 9 held-out buildings**, closed-door side rooms, test
  windows overlapping each other ≤ 10 %; every patrol scan is checked (fixed: the first version checked every third).

## 2. What exists vs what is new
| Need | Exists | New (prototype, CPU-tested) |
|---|---|---|
| Spatial memory over the online map | `LocalizationMP` / `PresenceMP` ConvGRU (read the Wi-Fi vector every scan) | nothing rebuilt; needs multi-stop never-seen training data |
| Temporal evidence over listens | none learned (hand-written Bayes in `listening_policy.py`, average in diagnostics) | `EvidenceAccumulator` (GRU / LSTM / causal Transformer / gated GRU), causal, 45–89 k parameters, 5 ms CPU |
| Observation reliability | two-window reliability head (did not help: 57.4 vs 58.3 %) | learned input gate inside the gated GRU (decides how much enters memory) |
| Selective prediction | validation-threshold 3-state (flagged) | SelectiveNet-style learned select head + risk–coverage evaluation |
| Where to listen | math teachers (baselines only) | `CandidateRanker`: candidates from navigation + STOP token, cross-attention to memory, duration head |
| Environment | `listening_policy.py` (flawed, kept) | `listening_env_v2.py`: online-map A*, clearance, real path time, 5.5 Hz LiDAR, visibility classes A–D, settings A/B, Sionna / bank / dry providers; self-test: 48 missions, 0 collisions, 0 budget violations, planned = executed |

## 3. Feasibility measured so far (CPU, development data only)
* **F1 learned accumulation** (`f1_feasibility.json`, 12 dev rooms / 9 groups, v4 observations, strict embedding):
  three stops — learned 0.732 vs plain average 0.721 (diff CI −0.033 … +0.052) vs single observation 0.666; learned three
  stops vs learned same place +0.084 (CI +0.017 … +0.207). **CONTINUE**: a learned accumulator can replace the hand-written
  average without loss; receiver *position diversity* is what carries the gain.
* **Multi-stop presence on the sealed test** (pre-registered): three stops 0.699 vs same place 0.623, recall at 5 % FA
  44.5 vs 33.5 % — PASS (presence, not localization).

## 4. Answers to the questions
* **Why did the listening policy fail?** First, the never-seen observations carried no presence signal (v5e,
  100k rays); second, the movers' "successes" came from physically invalid drives that exposed the person. The 10-point
  rule could not be met for that reason, not because of accumulation alone.
* **Attributable to implementation:** the unfair visibility and wall crossings (certain); the ray count (uncertain);
  v5e vs v4 (measured on controlled data, uncertain at n = 48).
* **Will learned accumulation help?** It is now justified as the *compliant replacement* (matches averaging); a gain
  beyond averaging is unproven.
* **Is a learned active policy justified?** Only conditionally: position diversity helps presence (two results), so a
  policy that chooses *where* has something to learn — but only once the observations carry evidence (v4-level or better)
  and it is trained from rendered outcomes, not a teacher.
* **Cheapest disproof per idea:** accumulator — F1 (done: survives); policy — counterfactual bank at ~25 positions for
  ~40 development scenarios: if the best-in-hindsight candidate is no better than patrol's, stop; localization — E3 on the
  same bank (within-2 m vs map-only and shuffled Wi-Fi).
* **Highest presence potential:** v4-or-better encoder + learned accumulator over position-diverse stops.
* **Highest localization potential (honestly low):** learned spatial memory (existing ConvGRU) trained on multi-stop
  never-seen sequences; the controlled result (50.7 %, oracle 76 %) says the amplitude observations do not carry it —
  complex CSI / multi-frequency results are pending.
* **Greatest novelty:** a learned "where and how long to listen" policy for a single moving Wi-Fi receiver, trained on
  counterfactual rendered outcomes, with a learned accumulator and selective output — no mathematical teacher.
* **Abandon:** hand-written Bayesian / information-gain teachers (non-compliant and measured useless here); straight-line
  movement; per-third-scan visibility checks; 100k-ray evaluation; treating Area 3 as held out.

## 5. Data and cost (measured rates)
Existing: 415 simulated missions (Areas 1–6, 56 procedural buildings; training lineage Areas 1–5 and Proc_01–48),
24 rendered three-stop rooms (5 × 10 s observations × 20 scenarios), 26 planned never-seen missions.
Rendering: ~3.6 s per 10 s observation per process at 200k rays (three-stop renders: ~6 min per 100 observations).
**Counterfactual bank** (enables supervised action values AND offline RL without re-rendering): per scenario ~25 reachable
lattice positions × 2 time slots × 10 s ≈ 50 observations ≈ 3 min. Development: 60 missions × 3 scenarios ≈ 9 GPU h
(≈ 4.5 h with 2 processes); confirmation: 14 missions × 3 scenarios × 2 seeds ≈ 4 h (2 h). Storage with complex CSI kept:
≈ 0.4 MB per observation → ≈ 6 GB (or ≈ 10 MB if only P + embeddings are kept). Training the accumulator / ranker:
minutes on CPU; deployment: ~5 ms per listen on CPU.

## 6. Plans (none launched)
* **Minimal (~6 h GPU):** (1) counterfactual bank for 20 development scenarios at 200k rays (1.5 h); (2) E1 learned vs
  diagnostic accumulation on it, with v4 and v5e observations side by side; (3) patrol vs best-in-hindsight candidate to
  bound any possible policy gain; (4) never-seen confirmation missions rendered and scored once (2 h + 30 min).
* **Recommended (~15 h GPU):** minimal + full development bank (4.5 h), CandidateRanker trained on counterfactual
  outcomes (supervised action values), E2 settings A and B, strict-ablation V0 vs V3 (4 h), then one confirmation run.
* **Comprehensive (~30 h GPU):** recommended + recurrent PPO on the bank, complex-CSI / multi-frequency variants if their
  pending results pass, walking + intermittently still people, device interference, wall-material sweep.

## 7. Compliance review items
SelectiveNet coverage loss (conventional supervised loss, listed); navigation (A*) for feasibility only; the ranker's
counterfactual targets are measured outcomes from rendered observations (not a teacher); the three-state thresholds
and the funnel remain flagged; Bayesian / IG policies are baselines only.

## References
Chen & Li 2023, differentiable particle filters overview https://arxiv.org/abs/2302.09639 ·
Hausknecht & Stone, DRQN https://arxiv.org/abs/1507.06527 · Pleines et al., recurrent PPO
https://arxiv.org/abs/2205.11104 and Memory Gym https://arxiv.org/abs/2309.17207 · Geifman & El-Yaniv, SelectiveNet
https://proceedings.mlr.press/v97/geifman19a.html and selective classification https://arxiv.org/abs/1705.08500 ·
GenNBV (RL next-best-view, 2024) via https://arxiv.org/html/2409.14891v3 (related) · CornerSense (Wi-Fi on mobile robots,
2025) https://zhrrygh.github.io/pdfs/2025%20CornerSense%20Virtual%20Path-augmented%20WiFi%20Sensing%20for%20Human%20Proximity%20Detection%20Around%20Corners%20on%20Mobile%20Robots.pdf

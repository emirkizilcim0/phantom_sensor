**[Final research report and Tuesday presentation guide](final_defense_2026-12-20/README.md)** | All 31 Transfers, an independent T31 walk audit, the simulator configuration, prior work and the hardware plan.

# Kiroshi Optics · Capstone research records

The project asks whether one robot carrying a single Wi-Fi receiver can locate a person who has stayed behind a wall throughout a mission in an unfamiliar building. The receiver uses one transmitter, its own pose and the LiDAR map built so far. The robot gets no prior floor plan or empty-room reference.

| Date in Istanbul | Record | What to use it for |
| --- | --- | --- |
| 14 Dec 2026 | [Before E1](pre_e1_2026-12-14/README.md) · [PDF](pre_e1_2026-12-14/model_baseline.pdf) · [Exact values](pre_e1_2026-12-14/baseline.json) | Installed v4 configuration, earlier candidates, sensor parsing and historical benchmarks |
| 15 Dec 2026 | [Through E2-0](through_e2_0_2026-12-15/README.md) · [Report catalogue](through_e2_0_2026-12-15/CATALOGUE.md) · [Comparison data](through_e2_0_2026-12-15/comparison.csv) | Simulator corrections, presence and localization experiments, architecture tests and research plans |
| 15 Dec 2026 | [Body candidates v2 and E2 clearance audit](body_candidates_2026-12-15/v2/README.md) · [Original prototypes](body_candidates_2026-12-15/README.md) | Revised meshes, 96 development trajectories and RF handoff. Radio validation pending. |
| 15 Dec 2026 | [Real ESP32 pilot brief for Claude](real_esp32_pilot_2026-12-15/CLAUDE_PROMPT.md) | Proposed eight-position study and recording checks. No physical data collected in this step. |
| 15 Dec 2026 | [V6-next: root causes, physical-optics body, V6 model](v6_next_2026-12-15/README.md) | Semester 1 simulation programme; ESP32 pilot paused. CPU only; decision point 1 |
| 16 Dec 2026 | [V6-next GPU-A: simulator validation and observability pilot](v6_next_2026-12-16/README.md) | H4-PO exploratory (G1, G4 failed). Positions identifiable in familiar rooms; unseen-room learning not yet tested |
| 16 Dec 2026 | [V6-next GPU-B-lite: learned localization in unseen buildings](v6_next_gpub_2026-12-16/README.md) | Inconclusive: no CSI gain over map-only; planted positive control not learned |
| 16 Dec 2026 | [V6-next 2-D learnability control](v6_next_learnability_2026-12-16/README.md) | Both encoders learn an AGC-robust 2-D planted cue (median 0.13–0.16 m); natural localization untested |
| 16 Dec 2026 | [V6 transfer_02: body, routes, multi-hypothesis](v6_transfer02_2026-12-16/README.md) | No reliable Wi-Fi gain in 14 new buildings; fused positive control failed |
| 16 Dec 2026 | [V6 Transfer 05: temporal Wi-Fi locator, moving person](v6_transfer_05_2026-12-16/README.md) | Rule failed; gain over map is learned geometry, not Wi-Fi; opt-in Pygame locator |
| 17 Dec 2026 | [Transfer 08 phase 1: T7 channel audit, matched streams, funnel](t8_2026-12-17/README.md) | T7 channel unconverged; no spatial gain over old worker; learned funnel failed; nothing promoted |
| 17 Dec 2026 | [Transfer 08 phase 2: multi-stop feasibility, original worker](t8_phase2_2026-12-17/README.md) | Multi-stop not established; walking single-position cue beats nuisance (63%); small motions decisive negative; breathing unobservable |

| 20 Dec 2026 | [Heatmap contours instead of one funnel](heatmap_display_2026-12-20/README.md) | Same-area heatmap search area holds the walker 82% vs 66% for the funnel; now the main display |
| 20 Dec 2026 | [Semester 1 final summary](final_summary_2026-12-20/README.md) | What works, what doesn't, why localization training stopped, and semester 2 plan (covers everything through Transfer 31) |

For the final capstone document, start with the [semester 1 final summary](final_summary_2026-12-20/README.md), then the [review notes](through_e2_0_2026-12-15/REVIEW.md). They explain which comparisons use the same task, which results came from simulation, and which questions remain open. Earlier presentation material is available in the [meeting brief](../meeting_briefing.pdf).

## Evidence to add after E2-0

| Question | Evidence needed |
| --- | --- |
| Does changing the simulated body improve realism? | Body-model sensitivity, convergence and comparison with marked real measurements |
| Can the network locate an unseen position? | Separate results for positions in familiar rooms and positions in unseen buildings |
| Does the robot work in real rooms? | Consented trials, full LiDAR visibility checks, actual listening and travel times, recall and false alarms |
| What changed in the deployed system? | Final checkpoint hashes, independent test results and installation record |

Keep each completed study in a new dated folder. The dated records preserve the evidence available at the time of each decision.

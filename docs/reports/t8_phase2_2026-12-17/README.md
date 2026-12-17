# Transfer 08 phase 2 · Multi-stop feasibility (original Pygame worker) · 17 December 2026 · simulation, development data only

**Decision: multi-stop spatial feasibility is NOT established. Per the frozen rules: no localization training (Phase 4), no funnel work (Phase 6), nothing promoted.** Pygame defaults, checkpoints and T7 are untouched, and no test building was generated or opened.

**What IS new:** with clean renders, independent noise and 163 walking missions, a learned matcher extracts genuine spatial information from a single-antenna listen of a WALKING hidden person. It reaches 63–65% pair accuracy, above a trajectory-nuisance matcher, no-person and shuffled controls. Moving the robot to collinear or non-collinear stops adds nothing measurable at an equal packet budget.

[Frozen rules with amendments R1, R2](../../../slam_out/v6_next/transfer_08_phase2/RULES.md) · [Phase-1 audit](../../../slam_out/v6_next/transfer_08_phase2/audit_phase1.json) · [Amendment to phase 1](../t8_2026-12-17/AMENDMENT_2026-12-17.md) · [Gate](../../../slam_out/v6_next/transfer_08_phase2/gate_R1.json) · [Walking](../../../slam_out/v6_next/transfer_08_phase2/learn_walk12.json) · [Small motions](../../../slam_out/v6_next/transfer_08_phase2/learn_small.json)

## Phase 1: audit and reproduction (details in the [amendment](../t8_2026-12-17/AMENDMENT_2026-12-17.md))
- **Reproduction:** the OLD worker's 61.4% (CI 54.2–68.4) reproduces bit-identically. It DID meet the frozen phase-1 "present" rule. The phase-1 summary saying no branch passed was wrong and is corrected.
- **Planted control:** the phase-1 plant was applied AFTER receiver noise, against the plan. Phase 2 injects it before noise on clean renders.
- **Noise:**
  - The OLD worker reuses the same `default_rng(0)` sequence in every building.
  - T7 synthesis drew independent noise.
  - The two shared the noise distribution, not the realization.
  - Phase-2 renders record clean amplitude and add independent, design-matched noise offline.
- **Shortcuts in the T6 data:**
  - A matcher with NO Wi-Fi, using trajectory properties only, reached 59.0%. Wi-Fi added to them gave CI −6.1 to +7.8 points, so the phase-1 statistic was not specific to propagation.
  - Descriptors do not encode speed, heading or noise order.
  - Dropping Tx-relative inputs lowers the result to 53.8%.

## Phase 2: design (frozen before rendering)
- **Layouts and missions:** 16 navigable development layouts (Walk6_001–020). Missions are 19 s long with continuous person trajectories and real robot travel (0.4 m/s plus 1 s turn per 1 m leg). The person is hidden from every LiDAR pose of every design and keeps ≥ 0.425 m clearance.
- **Equal budget:** 1,200 packets per design.

  | design | listens |
  |---|---|
  | A | one 12 s listen at s0 |
  | B | three 4 s listens at s0 |
  | C | collinear s0, s1, s2 |
  | D | non-collinear s0, s1, s3 |

  The five-stop designs E and F were not run (smallest test first).
- **Worker:** the original worker, unmodified. Its noise draw was zeroed only in the render process; noise of the worker's own distribution was added offline, independent per mission and identical across designs.

## Results (learned matcher, 4-fold building CV, 3 seeds; chance = 50%; 95% building bootstrap)
| condition | observable? | D natural | best single position | D − best | planted 2-D control, equidistant pairs (D) | verdict |
|---|---|---|---|---|---|---|
| breathing | **No**: ideal-detector d′ median 0.02 (max 22) | — | — | — | — | not observable in this backend |
| small motions (64 missions) | yes | 50.3% | A 54.9% | −4.7 (−15.1, +6.2) | **80.8% PASS** (B 65.6%) | **decisive negative** |
| walking (163 missions, R2) | yes | 63.1% (56.9–68.7) | A 63.6% | −0.6 (−9.4, +8.4) | 71.2% (fails 80%) | spatial cue at one position; multi-stop gain not shown |

- **Walking controls (D):**
  - geometry only 49.7%; shuffled CSI 48.4%; no person 49.5%;
  - trajectory nuisance 49.1%, so D − nuisance = **+13.9 points (CI +6.3 to +21.2)**;
  - CSI without receiver poses 65.4%; shuffled receiver poses 61.8%.
- **Collinear vs other designs (walking):** C natural 65.4%; C − B +3.2 (−2.6, +8.8); D − C −2.3 (−5.9, +1.2).
- **First walking run** (64 missions, kept as evidence): D 62.8% = B 62.8%; planted equidistant 63% (underpowered).
- **Which acceptance rules held for D:**
  - walking: ≥ 65% no; ≥ +5 over single position no; beats nuisance YES; planted ≥ 80% no; negative controls at chance YES;
  - small motions: planted ≥ 80% YES; everything else fails except the controls.

## What this means
1. In the original worker, a hidden **walking** person changes the single-link amplitude in a way that carries real, learnable spatial information. It is consistent and above every control, and it comes from one receiver position: removing receiver poses does not hurt.
2. Extra receiver positions, collinear or not, **did not increase** that information at a matched budget. Under small motions, where the learner provably can exploit multi-stop structure (planted control passed), natural CSI carried **no** spatial information at all.
3. **Breathing and still people are invisible** in this backend: the wood-box body changes the channel by about 1e-5, against 2e-2 receiver noise.
4. **Pair matching is not localization.** 63% pair accuracy is a weak cue. T6 already showed the same worker does not improve first-region choice in unseen buildings.
5. **Backend caveats:**
   - In many listens no traced ray reaches the body (exactly zero effect).
   - Body positions update once per 0.5 s segment, so the amplitude is piecewise constant (a timing artefact).
   - The box does not rotate.
   - The 2% noise convention is assumed.
   - Results depend on these simulation conventions, and real ESP32 behaviour is unknown.

## Compute and reproduction
- **GPU:** 1,937 of 2,700 s (pilot 20, gate 78, walking 521, small 483, extension 835). Ledger: `slam_out/v6_next/transfer_08_phase2/gpu.jsonl`.
- **CPU:** about 1 h of learning.
- **Storage:** renders (35 MB) in `D:/kiroshi_cache/v6_next/transfer_08_phase2`.

```powershell
python -B simulation/v6next/t8p2_audit.py
```

```powershell
python -B simulation/v6next/t8p2_missions.py
```

```powershell
python -B simulation/v6next/t8p2_render.py gate
```

Then the walking renders:

```powershell
python -B simulation/v6next/t8p2_render.py walk
```

```powershell
python -B simulation/v6next/t8p2_render.py small
```

```powershell
python -B simulation/v6next/t8p2_missions.py --extend
```

```powershell
python -B simulation/v6next/t8p2_render.py walk2
```

Then the learning tests:

```powershell
python -B simulation/v6next/t8p2_learn.py walk
```

```powershell
python -B simulation/v6next/t8p2_learn.py small
```

```powershell
python -B simulation/v6next/t8p2_learn.py walk12
```

## Options for the next decision
- **(a) Confirm the single-position walking cue** on the reserved fresh layouts (i = 601–700): one frozen test, about 15 GPU min. Then ask whether it improves actual first-region localization over T4 when walking is detected.
- **(b) Revisit multi-stop for walking** with more missions per building, or a stronger planted control design, before any architecture work.
- **(c) Stop pursuing radio localization.** Present Wi-Fi as walking detection plus a weak spatial cue.

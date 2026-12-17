# Next localization decision, after E2-0 (15 Dec 2026)

## Outcome classification

| architecture | planted control | natural clean CSI | outcome |
|---|---|---|---|
| **B** (pooled, early FiLM geometry) | **passes** (0.823; +0.31 over every shortcut) | 0.498 (no signal) | **Outcome C**: artificial control passes, natural fails |
| A (pooled, late) | fails (0.512) | 0.492 | **Outcome D** for this architecture: natural result inconclusive |
| C, D (tokens + Transformer) | fail (0.456 / 0.501; did not fit training) | 0.474 / 0.470 | **Outcome D**: representation or optimization problem in this implementation |

**Overall: Outcome C, with B as the valid instrument.** B is the only architecture shown to learn a person-sized CSI × geometry relation, and it finds no transferable natural along-route information on clean simulated CSI.

## What has been demonstrated
1. **Early geometry conditioning matters for learnability.**
   - A planted relation that needs CSI × geometry is learned when geometry modulates the CSI encoder before compression: B 0.823 vs A 0.512, a gain of +0.311 (CI 0.268–0.352).
   - It holds against CSI-only, geometry-only and shuffled-pose controls, with margins of +0.31 to +0.32.
2. **With that capable architecture, clean natural CSI gives chance-level along-route side across unseen building clusters:** 0.498 (CI 0.468–0.531).
3. **The null is consistent across many tests.**
   - 4 architectures, all 0.47–0.50.
   - E1.5's clean 25 Hz and 100 Hz runs and ESP32-impaired runs.
   - 6 additional representations on CPU, including complex, phase-invariant and static-profile, all with CIs including 0.5.
   - Every stratum.
4. **Within familiar scenes the natural side difference is learnable and survives impairment** (E1.5: 100% on unseen noise draws).

## What remains unknown
- Whether **2D** location is learnable across rooms when positions vary. E1 data have only 2 mirrored positions per room.
- Whether a **more realistic human body** produces a transferable cue. The simulated wood box is weakly scattering, and its near-stop dominance is 49.6%, no better than chance.
- Whether **real ESP32 CSI** separates positions within a scene and shows cues the simulator lacks.
- Whether **non-collinear routes** add identifiability.
- Whether **token or cross-stop attention** models would help if properly optimized. C and D did not fit the planted cue at the shared budget, so that question is open, not answered.

## Explanations genuinely rejected (for along-route side on E1 data)
- **Implementation defect:** planted controls pass; preflight checks are exact.
- **ESP32 impairment as the cause:** clean CSI fails equally.
- **Downsampling:** 100 Hz fails equally (E1.5).
- **Multitask interference / checkpoint selection:** dedicated side networks fail.
- **Lack of early geometry access:** B has it and is shown capable, and still finds nothing natural.
- **Missing phase or static information:** CPU probes are at chance (with the linear-probe limitation).

**Not rejected:**
- simulator realism (body model, static empty rooms);
- target diversity;
- measurement geometry;
- untested nonlinear representations;
- physical possibility in general.

## The measurement that would resolve each uncertainty

| uncertainty | decisive measurement | GPU | rendering |
|---|---|---|---|
| Real hardware contains within-scene and transferable spatial information? | **Real ESP32 pilot** (`REAL_ESP32_PILOT_GUIDE.md`) | 0 (B3c retrain for presence ≈ 2 min, optional) | 0 |
| Body model hides a transferable cue? | **Body-model sensitivity pilot:** 12 E1 links × 2 mirrored positions, wood box vs a higher-permittivity articulated body. Measure near-stop dominance and B's planted vs natural transfer. G (muscle cross-plates) needs more rays to converge spatially (Phase 3.5), so budget 4 M rays on few links. | ≈ 5 min training | ≈ 20–30 min |
| Is position learnable *within* rooms when positions vary (precondition for cross-room 2D)? | **Unseen-position pilot:** 12 E1 development rooms × 8 positions (both sides of the route, 1.5–4 m) × straight route × robot-side Tx × breathing. Train B on 6 positions per room, test on 2 held-out positions in the same rooms. Compare 2D heatmap against map-only and shuffled CSI. | ≈ 10 min | ≈ 50 min (96 missions × 30 s) |
| Cross-room 2D localization | E2-1 arbitrary positions (≥ 60 clusters × 8 positions) | ≈ 30 min | ≈ 4 h |
| Route geometry | L-route twin of the unseen-position pilot (same rooms and positions) | ≈ 5 min | ≈ 50 min |

## Is further GPU investment justified?

**On existing E1 data: no.** Five architecture/representation families have now come back null for natural along-route side with consistent controls. Another architecture on the same 2-position-per-room data would be "training because another architecture exists".

**On new data: only small decision pilots, in this order:**
1. **Real ESP32 pilot** (no GPU). It decides whether the simulator is representative.
2. **Body-model sensitivity pilot** (≈ 30 min rendering). Cheap, and it tests the most plausible simulator gap.
3. **Unseen-position pilot** (≈ 1 h rendering + 10 min training). A within-room position-generalization null would make cross-room 2D (E2-1, ≈ 4 h) very unlikely to pay off. A positive result would justify E2-1 with architecture B and its controls.

**Do not launch E2-1 or non-collinear rendering before (1)–(3) report.**

## If everything stays null
The defensible capstone result:
- reliable, honestly evaluated reference-free presence detection (B3c: 94.6% at 6.25% false alarms per 30 s mission, simulated);
- a rigorous, controlled demonstration that **one single-antenna link with three collinear sequential stops** did not transfer person-location information across unseen simulated rooms, with:
  - planted positive controls;
  - verified learnability within scenes;
  - an architecture shown capable of using geometry;
- a clear statement of what would be needed: more spatial diversity (antennas, bandwidth, links or routes), or real-data evidence.

**This is not a claim of physical impossibility.**

# Claude review of the body candidates (15 Dec 2026)

**Scope.** Independent CPU review of `simulation/body_candidate/` and the handoff.
- No GPU rendering or training was run.
- Codex's files are not modified.
- The running E2 pilot (configuration E) is untouched.

**Evidence labels:** **M** = measured here (CPU); **S** = from earlier project simulations; **J** = engineering judgement; **L** = literature.

## 1. Summary
1. **The geometry code is clean and reproducible.** All five CPU checks pass here as well (0.46 s, M). Orientation, closure, extent, non-overlap, motion continuity and adapter dispatch behave as described.
2. **The material choice is physically right; most other risks sit in Sionna behaviour, not geometry** (M/L):
   - ε_r 52, σ 1.8 S/m gives normal-incidence |Γ| = 0.76 (wood: 0.17) and about 4 dB of power loss per cm.
   - Every part is effectively opaque (thorax about 97 dB through two 0.12 m slabs; forearm about 35 dB).
   - The body's radio effect will therefore come from **reflection plus diffraction around it**, not transmission. The slab-thickness rule matters little.
3. **Four issues should be fixed or tested before any RF matrix:**
   - **(D1) 2 mm joint gaps:** spurious leak paths straight through an opaque body.
   - **(D2) 822 mesh edges:** diffraction cost, plus a convergence risk given that G, with about 9 body edges, did not converge even at 4M rays.
   - **(D3) Closed lossy solids gave *zero* paths behind them in the earlier isolated test**, even with edge diffraction (configuration F). Whether watertight shared-vertex meshes diffract in Sionna 2.2 is the decisive unknown.
   - **(D4) The Dr.Jit abort in directed-edge construction** must be reproduced or cleared on the CUDA variant.
4. **A cheaper candidate deserves an explicit, non-silent re-test:** the closed tissue body **without** diffraction.
   - It has realistic reflection strength and E-like cost.
   - It was rejected in Phase 3 (as F) because of the free-space total null behind it. In a furnished room, multipath may fill that shadow.
   - It must be evaluated with the same frozen in-room criteria, and its earlier rejection stated openly.

## 2. Context from the E2 pilot (Phase 1, 16 Dec; `slam_out/v6/e2_pilots/BODY_MODEL_CONVERGENCE.md`)

**Isolated shadow tests** (Phase 2.2, S):

| body | shadow |
|---|---|
| E: wood box | −2.6 to +0.8 dB (transparent) |
| F: muscle box | **zero paths**, diffraction on or off |
| G: muscle cross-plates + diffraction | 8.6–8.8 dB |

Measured human shadowing at 2.4 GHz is about 9–20 dB (L).

**G convergence (new 2M / 4M renders, S)**

| G at | drift vs 4M | person-effect seed noise |
|---|---|---|
| 1M | 0.38 | 0.84 |
| 2M | 0.51 | 0.64 |

The mirrored-position difference never reaches 3× the seed noise, so G is **rejected**: first-order Monte Carlo diffraction is the noise source. Cost: about 0.25, 0.5 and 1 s per trace at 1M, 2M and 4M (E about 0.1 s).

**E (6 rooms, S)**
- The person effect is numerically stable: the mirrored difference is 4.3× the person-effect seed noise.
- But it is weak (−34 dB relative to the channel) and not distance-consistent (near-stop dominance 5/12).

**Implication.** Any candidate that relies on diffraction inherits G's convergence problem, probably worse with about 90× more edges.

## 3. Findings

### Defects (fix before RF tests)

| id | file | finding | evidence | proposed fix |
|---|---|---|---|---|
| **D1** | `phantom.py` `_segmented` | Every stacked joint has a **2.0 mm gap** (abdomen–thorax, thorax–neck, neck–head, calf–thigh, foot–calf, hand–forearm, forearm–upper arm). Geometric ray tracing treats a 2 mm slit literally. At 1M rays the ray spacing at 3 m is about 1 cm, so some rays thread the slits and create **unattenuated leak paths through an opaque body**. Physically, a 2 mm slit is opaque at λ = 12 cm. This adds artefacts and seed noise. | M (gap measurements) | Overlap neighbouring parts by **≥ 6 mm**, so the ±2 mm chest motion can never open a slit. Better: merge every non-moving part into **one watertight mesh** and keep only the thorax (and abdomen, D7) separate. Add a CPU test that casts rays through every joint plane and requires a hit. |
| **D2** | geometry | **822 unique edges, 548 triangles** (segmented), against about 9 body edges for G and 12 for E. Sionna's edge diffraction samples scene edges by Monte Carlo, so cost and seed noise grow with edge count. | M | Build a **low-edge variant** (≤ 60 edges): torso + head as one prism, legs as one prism each, arms as one each. Make edge count an explicit factor in the convergence test. |
| **D3** | physics / Sionna | Closed lossy solids produced **no path behind the body** with diffraction enabled (F). The candidates' credibility therefore depends on whether **wedges of watertight shared-vertex meshes** generate diffracted paths in Sionna 2.2. The earlier box meshes split vertices per face. | S | First RF test: the isolated 6 m link, segmented vs a single watertight prism vs G. Check for **non-zero diffracted paths** and a shadow in 5–25 dB. If none, wedge diffraction is not available for closed lossy bodies, and the segmented candidate falls back to the no-diffraction variant. |
| **D4** | integration | The LLVM trial **aborted in Dr.Jit during directed-edge construction**. This may be a Sionna 2.2 edge-graph limitation, for example the fan triangles at the caps (all sharing vertex 0), or a variant-specific bug. | Codex report | Smoke test on **CUDA** with `diffraction` off, then on, for each candidate, in an isolated scene and one room. Capture the failing call. If it reproduces, try ring-quad caps (centre vertex) instead of fans. |
| **D5** | `phantom.py` | **Feet at z = 0.000**, coplanar with the floor plane. Coincident faces give ill-defined intersections. E's box also touches the floor, so this is inherited. | M | Lift the body by 2 mm, and do the same for the box in comparison scenes. |
| **D6** | clearance | The rest envelope is 0.275 m (arms); the section radius is 0.23–0.24 m at 0.8–1.0 m height and 0.226 m at the feet. The E1 L motion adds a lean of 5–12 cm, giving about 0.40 m. The E2 pilot positions used 0.3 m clearance from the 2D occupancy raster, so **the arms could intersect walls or furniture during a lean** at some positions. At LiDAR height (0.2–0.5 m) the section radius is 0.15 m, so the 0.2 m audit circle is conservative there. | M | Per mission: check the full 3D mesh trajectory against walls and furniture at all heights (sampled every packet segment). Reject or move positions that intersect. Keep the LiDAR audit on every scan as now. |

### Improvements (physics / realism)

| id | finding | proposed change |
|---|---|---|
| **D7** | Breathing moves **only the thorax** (4 mm peak to peak, 0.25 Hz, pure sinusoid). Quiet breathing moves the chest wall a few mm and the **abdomen several mm**, with natural variability. E1's B motion is a *whole-body* translation of 1–3 cm peak to peak, so a naive E-vs-segmented comparison changes **two** factors (body and motion amplitude). | (a) Body comparisons use the **identical rigid track** (handoff step 2, which Codex already proposes). (b) Realistic breathing: thorax and abdomen in phase, amplitude 3–8 mm drawn per mission, rate 0.2–0.33 Hz with slow rate and amplitude drift. (c) Optional whole-body postural sway (2–10 mm, < 0.5 Hz) as a separate, documented term. |
| **D8** | Material ε 52 / σ 1.8 (Januszkiewicz) differs slightly from the project's G (52.7 / 1.74, Gabriel muscle). The difference is negligible physically (|Γ| 0.76 both) but breaks one-factor comparisons with G. | Use 52.7 / 1.74 for the comparison. Optionally add a 2/3-muscle sensitivity case (ε ≈ 35, σ ≈ 1.2: |Γ| 0.72, 3.3 dB/cm). |
| **D9** | The per-face slab = half the maximum depth overestimates loss for oblique chords, which is irrelevant when opaque. For **hands and forearms** (slab 0.043 m) it is still about 17 dB per face. | Keep it, but document it as "opaque by construction". Do not tune slabs. |
| **D10** | Empty control: the adapter **removes** the human, but Scene6's E empty **parks the box far away** (`sim.AWAY`), and a parked box can still add paths. Matched empties must use the same convention for every body. | Use object removal for all bodies in the comparison, E included, through the same adapter path. |
| **D11** | Cache identity | Add the mesh SHA-256, code hash, material, yaw, anchor, motion and solver flags to every cache key. Use a separate cache root, as the handoff says. |

### Verified correct (CPU)
- Per-part OBJ files are centred on their bounding box, and the adapter sets `position` to the part centre. This is consistent with Sionna's bounding-box-centre placement, the bug found on 13 Dec.
- Velocity = Δposition × 100 / steps (m/s at 100 Hz), and the thorax alone moves when `shift = 0`.
- The breathing phase is anchored to the mission clock (continuous across stops). The facing-axis direction for yaw is correct.
- The adapter refuses segments longer than 10 packets.
- Object IDs are recorded for touch counting.

## 4. Proposed controlled comparison (no GPU until approved)

**Configurations, all at the same carrier, walls, depth 10 and 0.1 s segments**

| label | body | diffraction |
|---|---|---|
| E | wood box (reference) | off |
| E-d | wood box | on (solver-only control) |
| F* | closed muscle box, **re-test in rooms**; earlier rejected on the free-space null | off |
| G | muscle cross-plates | on |
| S1 | Codex segmented, corrected per D1, D5, D8 | on |
| S1-nd | the same | off |
| S2 | low-edge segmented (D2) | on |
| SCR | Codex screen | on |

**RF-0 smoke (about 2 GPU min).**
- Every configuration builds and traces on CUDA, isolated and in one room, with diffraction off and on.
- Record crashes, zero-path cases, touching-path counts and the per-trace time.

**RF-1 isolated plausibility (about 3–5 GPU min).**
- Setup: 6 m link, antennas at 1.2 m, body mid-link, yaw 0° and 90°, Rx offsets 0 / 0.1 / 0.3 / 0.6 m, rays 1M and 4M, seeds 1 and 101.
- **Shadow**, frozen as before: on-axis shadow in **5–25 dB** and non-zero paths.
- **Reflection:** a bistatic case with Tx and Rx on the same side, 30° apart. Report the body-reflected path power relative to E. The expected change from |Γ| alone is about +13 dB, used as a sanity check, **not** a target.
- **Gate:** only bodies that pass plausibility continue.

**RF-2 in-room convergence (the same frozen rule as Phase 1).**
- Phase 3 links (6 weak, 6 strong), windows 0 and 2, rays 1M / 2M / 4M, seeds 1 and 101 (4M: seed 1 on 4 links).
- **Converged at R** if all of:
  - median drift vs 4M ≤ 0.15;
  - median person-effect seed noise ≤ 0.15;
  - median dynamic seed correlation ≥ 0.8;
  - mirrored difference ≥ 3× the person-effect seed noise in ≥ 2/3 of cases.
- Also verify the 4M reference against a second 4M seed on 2 links.

**RF-3 sensitivity (6 rooms, mirrored pairs, 3 × 10 s, 0.1 s segments).**
- Same metrics as Phase 1b: person power relative to empty, temporal variation, near-stop dominance, spatial-to-noise ratio, ESP32 d′, cost.
- **One factor at a time:**
  1. the identical rigid track across bodies;
  2. segmented static vs chest/abdomen breathing with the same anchor.

**Affordability gate for any dataset use:** at most about 2× E per 30 s mission (≤ 60 s) at the converged ray count. Otherwise the body stays a diagnostic.

**Rules:** materials are never tuned for localization; rejections are recorded; a surviving body still needs comparison with real consenting recordings.

**Cost estimate**
- Measured per-trace times on this GPU: E about 0.1 s at 1M; G about 0.25 / 0.5 / 1.0 s at 1M / 2M / 4M.
- For S1 I assume (J) about 2–3× G with diffraction because of edges; for S1-nd and F* about 1–1.5× E.

| stage | configurations | estimate |
|---|---|---|
| RF-0 | all 8 | ≈ 2 min |
| RF-1 | all 8 (isolated scenes are cheap) | ≈ 3–5 min |
| RF-2 | F*, S1-nd (no diffraction) | ≈ 3–4 min each |
| RF-2 | S2, SCR (diffraction) | ≈ 8–10 min each |
| RF-2 | S1 (diffraction) | ≈ 20–25 min |
| RF-3 | 2 survivors | ≈ 2–30 min each (no-diffraction vs diffraction) |

**Recommended first approval:** RF-0 + RF-1 (**≤ 8 GPU min**). They settle D3 and D4 before any expensive convergence work.

## 5. What I would change first (priority)
1. Close the joint gaps (D1) and lift the feet (D5). Add the CPU joint-ray test.
2. Add the low-edge watertight variant (D2) and harmonize the material (D8).
3. Abdomen + thorax breathing with per-mission variability (D7), still decoupled from rigid sway.
4. 3D trajectory-vs-wall clearance check (D6).
5. Then RF-0 / RF-1 (≤ 8 GPU min, needs approval). They decide whether watertight tissue bodies diffract at all in Sionna 2.2, and whether the cheap no-diffraction tissue body (F*) gives credible in-room behaviour.

**Do not** use any candidate for training data until it passes RF-1 and RF-2 and the affordability gate.

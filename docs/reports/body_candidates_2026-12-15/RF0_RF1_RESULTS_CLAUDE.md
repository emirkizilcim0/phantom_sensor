# Body candidates: RF-0 and RF-1 results (15 Dec 2026)

**Approval:** RF-0 and RF-1 only, with a 480 s hard cap. **Used: 213.9 s.**
- Run 1: 43.9 s. It failed in every worker at the first bistatic step because NumPy floats were passed to the Sionna Tx position. Its outputs are kept in `run1_failed_numpy_float/`.
- Run 2: 170.0 s.

**Ledger:** `RF_GPU_LEDGER.jsonl`.

**Not run:** RF-2, RF-3, data, training, installation. Each body ran in its own subprocess (CUDA / Dr.Jit isolation).

**Fixes before any measurement**, from Codex's review of `body_rf.py`:
1. a **common yaw convention** (yaw 0 = chest faces +Y = side-on to the X-axis link; yaw 90 = broadside) for E, F*, G, S1, S2 and SCR. My first draft had E, F* and G reversed;
2. **body-path power** is measured separately from total power (LoS and non-body paths excluded);
3. G's parked original box is **removed** in the room test, with an assertion. The isolated G scene never contained it.

RF had not started when these were applied, so **no measurement was affected**.

## RF-0: construction (CUDA, isolated scene and one development room)

**Room case:** dev_10, the first manifest position not flagged by any clearance check; centre stop; 3 traces of 10 packets; identical motion track for every body.

**Build results**
- **All 7 configurations (E, G, S2, S1, matched EMPTY, F*, SCR) built and traced on CUDA, with diffraction off and on.**
- No Dr.Jit / directed-edge abort occurred (Codex's LLVM failure did not reproduce on CUDA). All channel outputs were finite.
- Human objects present per scene, as logged:
  - E: `human`; G: `human_cross` only (parked box removed);
  - S2: `candidate_compact`; S1: 16 `candidate_*` parts; SCR: `candidate_screen`;
  - **EMPTY: none**.

**Paths per trace in the room**

| | without diffraction | with diffraction |
|---|---|---|
| all paths | about 200–210 | about 1,404–1,438 (walls' edges included) |

Body-touching paths per trace:

| body | diffraction off | diffraction on |
|---|---|---|
| E | 14 | 38–40 |
| F* | 9 | 50 |
| G | 4–5 | 41–44 |
| S2 | 8 | 29–34 |
| S1 | 2–4 | 9–11 |
| SCR | 12–13 | 33–37 |

**Room wall time for 3 traces plus build:**

| setting | time |
|---|---|
| E | 5.5 s (7.1 s with diffraction) |
| S1 with diffraction | 14.1 s |
| others | 3.4–7.7 s |

## RF-1: isolated plausibility

**Setup:** 6 m link, antennas at 1.2 m, body mid-link, Rx offsets 0 / 0.1 / 0.3 / 0.6 m; on-axis at 1M (seed 1) and 4M (seeds 1 and 101).

**Frozen gate:** on-axis shadow **5–25 dB** with **non-zero paths**, applied to **both** coherent and power-sum shadows, for every ray/seed case. A body passes only if it passes at **both** orientations.

| body (diffraction) | yaw 0 (side-on): coherent / power-sum shadow | yaw 90 (broadside) | gate |
|---|---|---|---|
| E (off) | 5.9 / **−2.8** dB | 8.9 / −2.6 | fail (power rises: transparent) |
| E (on) | −4.8 / −4.5 | −0.2..2.9 / −3.9..−4.3 | fail |
| F*: closed muscle box (off / on) | **zero paths** | **zero paths** | fail (total null, as in Phase 2.2) |
| G: cross-plates (off) | zero paths | zero paths | fail |
| **G (on)** | **3.1 / 6.2** | **7.6 / 8.8** | **broadside passes, side-on fails** |
| **S2: closed compact (off / on)** | **zero paths** | **zero paths** | **fail: no diffracted paths around a closed lossy body** |
| S1: segmented (off) | zero paths | zero (one 4M path) | fail |
| S1 (on) | zero at 1M; 14.1–14.9 dB at 4M (1–2 paths) | 25.1 / 29.4 at 1M; 23.4 / 28.9 at 4M | fail (unstable; > 25 dB) |
| SCR: sheet (off / on) | 0 dB (edge-on, invisible) | zero paths / 1.2 coh, 6.2 power | fail |

Per-trace isolated times (median / max): E 0.13 / 2.2 s; G 0.05 / 1.9 s; S2 0.06 / 1.8 s; S1 0.11 / 4.4 s; SCR 0.04 / 1.0 s. The maxima are first-call compilation.

**Bistatic reflection** (Tx and Rx 3 m from the body, 30° apart, same side, 1M rays; **body-interacting paths only**, LoS excluded)

| body | body-path power, diffraction off | diffraction on |
|---|---|---|
| E | −68.8 dB (yaw 0) / −69.0 (yaw 90) | −67.4 / −68.2 |
| F* | **−57.4 / −57.8** | −56.5 / −57.2 |
| G | no body path / none | −60.5 / −60.7 |
| S2 | none / **−57.8** | −67.9 / −56.7 |
| S1 | none / none | none / −62.4 |
| SCR | none / −58.1 | −101.7 / −57.2 |

- Tissue faces reflect about **11 dB more strongly than wood** (F* −57.4 vs E −68.8). This is close to the |Γ|-based expectation of about 13 dB, used as a sanity check, not a target.
- Whether a specular reflection exists depends on yaw and on face orientation.

## Conclusions
1. **No candidate passes the frozen isolated gate at both orientations.** Only G (broadside, with diffraction) passes at one yaw. **S2 and S1 do not resolve the shadow problem.**
2. **Watertight closed lossy bodies give no diffracted paths around them in Sionna 2.2**, whether a box (F*), the compact loft (S2) or, mostly, the 16 overlapping segments (S1). The only shadow fill comes from **open-surface free edges** (G plates, SCR sheet). Edge count is not the issue; topology is.
3. **S1's** few diffracted paths are sparse and unstable: zero at 1M side-on, more than 25 dB broadside. They probably come from the overlap seams, not physical body diffraction.
4. **CUDA compatibility is confirmed**, and the directed-edge abort does not occur on CUDA.
5. Earlier finding still stands: G **failed the in-room convergence rule** at 1M and 2M (Phase 1). So no body model is currently both plausible and stable.

## Implications and options (not run, no request implied)
- **Open-surface bodies** (plates, sheets, or an open "shell" of tissue plates) are the only geometry Sionna 2.2 diffracts around. They need far more rays for convergence (G: unconverged at 4M).
- **Alternatives outside first-order ray diffraction:**
  - a precomputed body-scattering pattern (for example a full-wave or physical-optics model of a tissue cylinder) applied as a learned or tabulated object response;
  - a Sionna version with better diffraction or creeping-wave support;
  - real measurements, the strongest check.
- **E remains the only converged body**, and it is physically implausible: transparent, weakly reflecting. **This simulator limitation remains open**, and all E2 results are conditional on it.


---
**Erratum (15 Dec 2026):** see `../e2_pilots/ERRATUM_2026-12-15.md` §3. The closed-body null and the reflection statements are limited to these isolated geometries and settings. "Body-path power" includes all body-interacting paths, not specular-only.

# Pilot v2 decision rules (FROZEN 15 Dec 2026; implemented in `scripts/real_esp32_v2/evaluate.py: decision`)

**Primary analysis:** leave-one-position-out (LOPO), occupied trials, dataset `main` (no Tx pose).

**Per room**
- **Strongest non-CSI baseline:** the lowest median 2D error among
  - the geometry + map model,
  - the training-position prior,
  - the route centre.
- **Δ** = median error (strongest baseline) − median error (full CSI model).
- **95% CI:** position-cluster bootstrap. The 8 marks are the resampling units, 5,000 resamples, seed 1.
- **Swap support** (leave-two-positions-out, 4 frozen pairs), all of:
  - fraction of swaps moving > 0.05 m toward the donor's mark > 0.5;
  - pair-cluster bootstrap CI lower bound > 0.5;
  - mean prediction shift ≥ 0.25 m.

**Verdicts**

| verdict | rule |
|---|---|
| **POSITIVE SPATIAL PILOT** | in **both** rooms: Δ ≥ **0.30 m** **and** CI lower bound > 0 **and** swap support |
| **NO MEASURABLE GAIN** | in **both** rooms: CI upper bound of Δ < 0.30 m |
| **INCONCLUSIVE** | anything else, including a missing room or analysis, or fewer than 2 rooms |

**Missing cases**
- A planned trial with no passing attempt is **excluded** and listed in `index.json` (`missing`).
- If any mark ends up with fewer than 6 of its 12 occupied trials, or a room has fewer than 85 occupied trials, that room's result is reported but the pilot verdict is **INCONCLUSIVE**.

**Unchangeable rules**
- The 0.30 m target (inherited from E2) is **not** lowered after results.
- **A route or subgroup chosen after looking at results cannot rescue a failed primary analysis.**
- **Proximity correlation alone is never a pass.**
- The metadata-only check must not beat the training-position prior by ≥ 0.30 m. If it does, the collection order leaks the mark: the run is invalid, and the cause is investigated before any interpretation.

**Transfer (R01 → R02, R02 → R01)**
- Reported per direction with the same metrics against the target room's route centre and the source prior.
- Feasibility evidence only, with no verdict of its own. Two rooms are never independent buildings unless they are in different buildings.

**After the verdict**

| outcome | next step |
|---|---|
| QC or the planted test fails | fix the pipeline before collecting or interpreting |
| Only familiar marks work (repeatability) | report fingerprint repeatability; investigate time, posture and session shortcuts before proposing denser marks |
| Held-out marks work but transfer fails | room-specific learning; propose a small independent-building study; no deployment claim |
| Both transfer directions also improve | propose a preregistered confirmation on fresh buildings with frozen weights, no calibration; stop for approval |
| Uncertain | quantify the additional independent data needed (`power.py`) |
| No useful spatial response | preserve the negative evidence and evaluate presence separately; do not infer impossibility from two rooms |

**Power (frozen assumptions, `power_simulation.json`)**
- A true 0.30 m gain gives POSITIVE only about 10–12% of the time (about 90% INCONCLUSIVE).
- A ≥ 0.6 m gain gives POSITIVE ≥ 93% of the time.
- With no signal, POSITIVE never occurs (0%).
- **Caveat:** a bootstrap over only 8 marks per room can understate the variance.

# Transfer 08 phase 1 · Decision point · 17 December 2026 (simulation only)

**Nothing is promoted. The Pygame default is unchanged, and the regression checks pass.**
- **T7 channel:** not converged, and its body dynamics are not credible enough to adopt.
- **Spatial information:** T7 adds none over the existing worker on matched streams.
- **Funnel:** the learned narrower region failed validation.

Both branches stopped before any fresh test. Walk6_401–412 and every T7 file were left untouched.

[Frozen plan](../../../slam_out/v6_next/transfer_08/PLAN.md) · [Channel audit](../../../slam_out/v6_next/transfer_08/channel_audit.json) · [Spatial test](../../../slam_out/v6_next/transfer_08/spatial.json) · [Funnel](../../../slam_out/v6_next/transfer_08/funnel.json) · [GPU ledger](../../../slam_out/v6_next/transfer_08/gpu.jsonl)

## 1. T7 channel audit (training layouts Walk6_001–003, hidden walks 0–1)
- The generalised synthesizer reproduces T7's saved field to a relative error of 4e-8.
- Only the 1M-ray T7 caches serve as references; they are never mixed with the 200k caches.
- All variants use identical noise draws. "Spatial" means the descriptor difference between two walks in the same room.

| comparison | body-field change (median) | descriptor change ÷ spatial difference |
|---|---|---|
| anchor stride 0.5 s vs 0.125 s | **50%** | **0.40** |
| 0.25 s vs 0.125 s | **25%** (rule ≤ 10%) | 0.16 |
| one vs three height references | 18% (rule ≤ 25%) | 0.13 |
| 200k vs 1M rays | 1.5% | 0.003 |
| ray seed 1 vs 2 vs 3 | 0% | 0 |
| limb gait vs rigid body | 74% | 0.27 |

- **Not converged.** Translating each part's plane-wave phase across 0.5 s anchors (about 0.4 m of walking) is far from the finer-stride result. Even 0.25 s differs by 25% from 0.125 s.
- **Seeds are not independent.** Sionna's sampling is deterministic, so ray seeds have no effect and cannot test convergence. Ray-count convergence (1.5%) is the only Monte-Carlo check available.
- **The limb small-angle approximation is invalid.** Exact rotation of a leg (5.8°) or arm (8.6°) about the hip or shoulder, compared with T7's translation, gives 103% and 80% relative S-matrix error.
- **Body bounds:** the body reaches 0.373 m, slightly beyond the 0.36 m envelope used for the hidden-visibility checks.
- **Levels:** body −11 to −35 dB relative to the background, against −34 dB receiver noise (2% of mean amplitude, a simulated convention).
- **Doppler and crossfade:** Doppler content beyond 2·v_max/λ is 0.2%. Crossfade lines at 2 Hz are not elevated (ratio 0.78). Phase-rate jumps at crossfade midpoints are slightly elevated (0.18 vs 0.15 rad).
- **Shadow:** there is no explicit occlusion term. Walks pass within 0.5 m of the Tx–Rx line in 7% of samples; strong reflected paths were not checked.
- **Overall:** with the earlier G1/G4 failures of H4-PO, **the T7 channel is unresolved**, and any T7-based result is conditional on it.

## 2. Matched OLD-worker vs T7 streams (32 development layouts; same walks, robot pose, Tx and noise convention)
Within-room pair matching of two hidden walking targets at least 1 m apart. 4-fold building-grouped cross-validation, 3 seeds; 95% intervals by building bootstrap. Chance = 50%.

| backend | natural | no person | geometry only | planted (survives normalisation) | frozen "present" rule |
|---|---|---|---|---|---|
| OLD Pygame worker | **61.4%** (54.2–68.4) | 48.7% | 49.6% | 86.6% | met |
| T7 | 62.2% (54.3–69.7) | 47.7% | 49.6% | **76.4%** (< 80%) | not met |

- **No improvement from T7:** T7 minus OLD is +0.8 points (−6.6 to +8.1).
- **A weak cue exists in the OLD worker** on development layouts. T6 already showed it does not turn into a better first search region in unseen buildings. Pair matching is easier than localisation and is not a localisation rate.
- **Single-stop evidence stays weak.** Following the instructions, the next priority is measured changes across feasible non-collinear stops, not more architectures.
- **Not tested:** end-to-end tracker replay with T7 streams. T7 fields exist only for packets 400–800, so the 800-packet causal replay cannot be matched without new traces. It was not run because the channel is unresolved.

## 3. Funnel (the 8 validation layouts, the same 227 detected hidden checks out of 432)
| display | coverage | mean area | area with ≥ 0.30 m clearance | covered over all hidden checks (misses count) |
|---|---|---|---|---|
| existing 150° sector | 84.6% | 37.5 m² | 54% | 44.4% |
| T7 120° cap | 79.7% | 30.0 m² | 60% | 41.9% |
| learned highest-density region at τ = 0.6 | 79.3% | 37.5 m² | 42% | 41.7% |
| learned highest-density region at τ = 0.5, with the tracker-centre disk | 66.5% | 30.1 m² | 45% | 35.0% |

- **Learned region:** no setting met coverage ≥ existing − 2 points with area ≤ 85%. **FAILED.** At equal area it covers less than the sector and contains less clear floor.
- **120° cap:** it loses 4.9 points for 20% less area on full replay. It already failed T7's test (−11 points), so it is not promoted.
- **Detection:** 205 of 432 hidden checks were missed. Displays appeared at 4 of 216 empty checks.
- **Presence and joint metrics:** standalone presence is unchanged from T6 ([walking report](../walking_2026-12-17/README.md)). The joint column above counts missed detections as failures.
- **Replay type:** all scans come from T6 fixed-pose replays with real online scans. SLAM drift is not included.

## Compute and reproduction
- **Compute:** GPU 84.5 s (channel-audit traces, ledger `slam_out/v6_next/transfer_08/gpu.jsonl`). CPU about 20 min for synthesis, the spatial cross-validation and the funnel.
- **Storage:** bulky traces in `D:/kiroshi_cache/v6_next/transfer_08`; C: had 4.4 GB free.

```powershell
python -B simulation/v6next/t8_channel.py trace
```

```powershell
python -B simulation/v6next/t8_channel.py audit
```

```powershell
python -B simulation/v6next/t8_spatial.py
```

```powershell
python -B simulation/v6next/t8_funnel.py
```

```powershell
python -B simulation/v6next/t6_checks.py
```

```powershell
python -B simulation/v6next/t6_smoke.py
```

The last two are the regression checks; both PASS.

## Remaining limitations and the next decision
- Simulation only; the 2% receiver noise convention is assumed; H4-PO validation failures remain.
- The OLD worker's cue was measured on development layouts only, with no fresh test because nothing would be promoted.
- Seeds cannot test Monte-Carlo variance.
- **Options:**
  - (a) a multi-stop study: measure changes across feasible non-collinear robot stops in the OLD worker on fresh layouts;
  - (b) rebuild T7 dynamics with per-packet re-tracing or exact limb rotation before any further T7 use;
  - (c) stop the radio-localisation line and present Wi-Fi as presence plus search aid.

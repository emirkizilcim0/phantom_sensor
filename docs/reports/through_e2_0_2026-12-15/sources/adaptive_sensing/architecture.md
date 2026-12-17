# Context-conditioned networks for v6 — architecture and reproducible commands

All code is new (`models/adaptive_nets.py`, `models/adaptive_feasibility.py`); `models/active_sensing_nets.py` and
`models/accumulator_feasibility.py` are unchanged and serve as the reproduction baseline. Nothing is installed.

## Modules
| Module | What it is | Parameters | CPU cost |
|---|---|---|---|
| `ContextEncoder` | one linear projection per named input group (pose, move, Tx, time, map, quality …), summed, MLP; any group can be switched off (learned "missing" vector) | ~3–5 k | — |
| `FiLM` | `y = (1 + Δγ(c)) ⊙ x + β(c)`, generator's last layer zero-initialised → exact identity at start (checked) | 16 generated values per stop for the 8-value embedding | — |
| `FilmAccumulator` A3 | GRU, P + embedding + concatenated context | 9.3 k | 0.42 ms / 3 stops |
| A4 | same, wider (d = 44), parameter budget ≥ the FiLM models | 15.4 k | 0.41 ms |
| A5 | FiLM on the embedding (F1 placement), P unmodulated, GRU | 9.9 k | 0.50 ms |
| A6 | A5 + learned scalar input gate | 12.0 k | 0.57 ms |
| A7 | A6 + online-map context (route LiDAR, map at the decision stop) | 13.2 k | — |
| `NeuralSpatialScorer` | one shared scorer for every candidate cell + an EMPTY token; C2 map only, L2 concatenation, L3 candidate-specific FiLM, L4 candidate FiLM per stop + GRU over stops | 2.5 k / 11.4 k / 13.5 k / 20.0 k | 0.2–1.0 ms for 196 cells |
| `GatedFusion` | concat / MLP / GMU / FiLM fusion of two branches | 0.6–3.7 k | — |
| `TwoExpertMoE` | two experts + learned router, utilisation regulariser | 1.1 k | — |

F2 (FiLM on intermediate temporal CNN features) and F3 (on subcarrier tokens) are prepared as placements of the same
`FiLM` module inside `csi_presence_free.CsiPresenceNet.conv` / `complex_csi_net.SubcarrierAttention.tok`; **not built**,
because F1 showed no benefit (rule P2).

## Inputs (strict list)
Per stop: P(person) (unmodulated), 8-value Wi-Fi embedding (detour value dropped), stop position in the route frame,
move since the previous stop, Tx relative to the stop, elapsed time, duration; optional online-map context from the
robot's own LiDAR scans. Spatial candidates: cell position relative to each stop and to the Tx, local online-map
fractions (free / occupied / unknown, cell and 1.5 m neighbourhood). **Never**: person position, true map, wall counts,
detour or ellipse maps, room / building identity, absolute dataset coordinates, future scans.

## Commands (CPU, development data only)
```
python -m models.adaptive_nets smoke
python -m models.adaptive_feasibility observability
python -m models.adaptive_feasibility presence
python -m models.adaptive_feasibility spatial
python -m models.adaptive_feasibility figures
```
## Future authorized runs (not launched)
A strict re-run needs a strict Wi-Fi encoder first (`models/strict_candidate.py wifi --variant V3`, ~1 h GPU), then the
same commands with its embeddings (re-extract features with `spatial_feasibility.py features` pointed at the strict
checkpoint, ~10 min CPU). Rendering / bank costs: `slam_out/active/report.md` §5.

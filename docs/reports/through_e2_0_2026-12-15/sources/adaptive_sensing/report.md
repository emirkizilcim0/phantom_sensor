# Context-conditioned networks (FiLM) for v6 — decision report

13 December 2026. **Exploratory, development rooms only** (240 scenarios, 9 room-overlap groups, 3 seeds, frozen v4
Wi-Fi embedding with inherited detour supervision). Rules written first: [rules.txt](rules.txt). Architecture and
commands: [architecture.md](architecture.md). Nothing installed; no GPU used; no existing result changed.

## 1. Simulator observability (the dominant fact)
Clean complex renders of the 12 development rooms, 720 occupied observations ([observability.json](observability.json)):
**369 (51 %) identical to the empty room** (relative difference < 1e-5), 100 static, 6 zero, 112 weak (< 2 %
variation, the simulated noise level), 133 strong (18 %). Of 144 three-stop hidden-person sequences, **68 (47 %) carry
no person effect at any stop**, 31 weak only, 45 strong at ≥ 1 stop. (Threshold sensitivity: identical = 92 / 369 / 406
at 1e-7 / 1e-5 / 1e-4.) These cases stay in every primary result below.

## 2. Presence ([feasibility.json](feasibility.json))
| Variant | Params | AUC | Recall @ 10 % FA |
|---|---|---|---|
| A0 single observation | — | 0.666 | 0.40 |
| A1 average, 3 stops (diagnostic) | — | 0.721 | 0.52 |
| A2 existing gated GRU (**reproduced exactly**) | 9 k | 0.732 | 0.52 |
| **A3 GRU + concatenated context** | 9.3 k | **0.752** | **0.56** |
| A4 wider GRU (param-matched) | 15.4 k | 0.751 | 0.56 |
| A5 FiLM GRU | 9.9 k | 0.720 | 0.49 |
| A6 FiLM gated GRU | 12.0 k | 0.708 | 0.48 |
| A7 FiLM gated GRU + online map | 13.2 k | 0.679 | 0.51 |
| C1 context only / C9 time + trajectory only | | 0.500 / 0.500 | 0.08 |
| C5 A6 with shuffled context | | 0.704 | 0.50 |
| C4 A7 with shuffled Wi-Fi | | 0.526 | 0.14 |

* **P1** reproduction OK. **P2: no measurable FiLM benefit** — every FiLM variant is below the strongest conventional
  model (A3), and A6 with *shuffled* context equals A6 with real context (+0.005, CI −0.030 … +0.046): the modulation does
  not use the sensing context. Generated scales are large (mean |γ − 1| 2.1–2.9, 95th percentile 4.4–6.7): extra,
  unstable capacity rather than gentle conditioning ([figure](figures/film_parameters.png)). **P3** shortcut controls
  clean (context / trajectory alone 0.500).
* **By observability** (AUC, person category vs all empties): strong ≥ 1 stop 0.94–0.96 for every model; weak only
  0.87–0.92; unobservable 0.54–0.63. Architecture differences are small next to observability.

## 3. Localization ([ablations.json](ablations.json), [figure](figures/heatmaps_map_vs_wifi_vs_shuffled.png))
Heatmap over 400 route-frame cells (0.5 m) + EMPTY; misses counted in every within-x metric.
| Variant | Matched side | Within 1 / 2 / 3 m | Side flips on L/R Wi-Fi swap | P(empty) AUC |
|---|---|---|---|---|
| C2 online map only | 50.0 % | 0 / 0 / 0 % | 0 % | 0.50 |
| L2 shared scorer, concat | 51.4 % | 2.1 / 8.3 / 10.9 % | 2.8 % | 0.69 |
| L3 candidate-specific FiLM | 50.0 % | 1.6 / 6.8 / 7.8 % | 0 % | 0.71 |
| L4 candidate FiLM per stop + GRU | 50.0 % | 1.6 / 12.0 / 17.2 % | 0 % | 0.72 |
| C4 L4 with shuffled Wi-Fi | 50.0 % | 3.6 / 12.5 / 17.7 % | 0 % | 0.72 |

**S2: NOT shown.** Best Wi-Fi variant vs shuffled: +1.4 side points (CI 0 … +5.6); swapping the Wi-Fi between the left
and right member of a matched pair flips the predicted side in 0–2.8 % of pairs (needed ≥ 60 %). The heatmaps have the
same shape with real, shuffled or no Wi-Fi: the spatial distribution is a map / route prior; Wi-Fi only moves P(empty).
L5 (ConvGRU integration) was not built — nothing to integrate.

## 4. Fusion / experts ([complementarity.json](complementarity.json))
Embedding-GRU vs amplitude-statistics classifier: errors correlated 0.58; both wrong 32.5 %; disagreement 20.8 % vs 49 %
expected under independence → **no fusion, no MoE** (rule). Complex-I/Q and multi-frequency branches: to be tested the
same way when their evaluations finish.

## 5. Answers
* **Does feature modulation improve presence?** No (−0.03 to −0.07 AUC vs a plain GRU; equal with shuffled context).
* **Hidden-person localization?** No — and nothing else tested does either: no variant extracts side or position from
  the Wi-Fi in these data.
* **Generalisation across environments?** Not testable here (development rooms only); nothing to carry forward.
* **Accumulation beyond an ordinary GRU?** No; the plain concatenated GRU is best (0.752).
* **Anything beyond map geometry?** For position, no. For presence, yes — the Wi-Fi drives it (controls 0.50).
* **Include in v6:** the plain GRU accumulator with concatenated context (A3), retrained on a strict encoder.
* **Reject:** FiLM (F1–F3), candidate-specific FiLM scoring, fusion and MoE (no complementary branch), hypernetworks /
  dynamic convolution.
* **Expensive work justified:** only **simulator observability**: one-setting-at-a-time render tests (rays, interaction
  depth, human body model / material, diffuse scattering) on ~6 weak and ~6 strong development links (≈ 1–2 GPU h). Until
  far fewer than half of hidden-person observations are identical to empty, training campaigns on this data mostly learn
  from scenes in which the simulated Wi-Fi cannot see the person; a localization claim cannot be tested there.

## 6. Budgets (not launched)
* **Minimal (~2 h GPU):** observability sweep above; re-check the presence result on the observable subset with a
  strict encoder (`strict_candidate.py wifi --variant V3`, ~1 h).
* **Recommended (~8 h):** minimal + strict A3 accumulator on a re-rendered (observability-fixed) development set
  (~4 h render) + confirmation on the 14 never-seen missions (~2 h).
* **Comprehensive (~20 h):** recommended + re-test spatial scoring (L2/L4) on the observability-fixed data with the
  complex and multi-frequency branches, only if their own evaluations show spatial information.
Deployment cost of the recommended accumulator: 9 k parameters, ~0.4 ms per decision on CPU.

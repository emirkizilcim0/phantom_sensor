# Heatmap contours instead of one funnel

**20 December 2026 · Simulation · No training**

**Decision: show the heatmap as the main search display.** The rule in [RULE.md](RULE.md) was written before any comparison was computed, and it passed. The Lunar (T26, F5) funnel stays on screen as a thin outline.

![Simulator with the heatmap search area and core](../../assets/simulator_t26.png)

## What changed in the simulator

The funnel is cut from the T26 probability heatmap. The decoder picks the one wedge, with a fixed area, that holds the most probability. When the heatmap has two or more hot spots, one wedge must either grow wide or drop one of them.

The display now cuts the search area straight from the heatmap:

* **Purple search area:** the most likely 0.6 m cells, with the same total area as the funnel. It can be several pieces.
* **Pink core:** the smallest set of most likely cells holding half the probability. Look here first.
* **Orange funnel:** now a light outline only.

The panel shows both areas in m², and the hint line gives their measured hit rates. Code: [`models/heat_contours.py`](../../../models/heat_contours.py), drawn by `Dashboard.draw_contours` in [`slam/rx_dashboard.py`](../../../slam/rx_dashboard.py).

## Results

The data are the saved predictions of the deployed configuration on the T26 test buildings: 288 ordinary walks in 36 buildings and 144 range-matched walks in 18. Both areas have exactly the same size on every walk. Intervals come from 5,000 paired resamples of whole buildings.

| Display (same area) | Ordinary | Range-matched |
|---|---:|---:|
| Funnel (current F5) | 190 (66.0%) | 77 (53.5%) |
| Heatmap area, polar cells | 238 (82.6%) | 101 (70.1%) |
| **Heatmap area, simulator grid** (what is drawn) | **237 (82.3%)** | **94 (65.3%)** |
| Difference, simulator grid | +16.3 points (+8.7 to +24.3) | +11.8 points (+3.5 to +20.8) |

* On the polar cells, the heatmap area rescued 67 ordinary walks that the funnel missed and lost 19.
* The pink core averages 12 m². It contains the walker on 44% of ordinary and 38% of matched walks.
* The heatmap is somewhat overconfident. Its 80%-probability region contained the walker 73% (ordinary) and 60% (matched) of the time. That is why the screen states measured hit rates, not model probabilities.
* The equal-area region usually has a main piece (median 62% of the area) plus one to three smaller pieces. 98% of its area lies in pieces of at least 2 m².

## Checks

* The funnel count, 190 of 288, equals the T26 report.
* A heatmap rotated by 180° drops to 14%, so the cell orientation is right.
* 26 matched endpoints lie exactly on a 0.6 m cell edge. They count as inside if either neighbouring cell is selected, because the grid is stored in float32.
* The display regression (`scripts/brand/render_screenshots.py`, which runs the T28 fixture) passes.

## Limits

* These buildings were already used for the T26 decision. The method has no tuned parameters, but this is a re-analysis, not a fresh test.
* Several pieces mean more travel than one wedge. Search circle 1 still gives the order.
* Everything here is simulation.

Reproduce: `python -B simulation/v6next/heat_contour_check.py` (writes [results.json](results.json)).

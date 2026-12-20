# Transfer 13 • Prioritizing a smaller search area

The learned replacement failed its retention and ranking criteria. The existing model and full funnel remain available unchanged. Select F3 and T12 focus to see high-priority cells in blue during active search. These can lie outside the orange funnel. The blue overlay replaces the continuous heatmap while enabled.

![A missed target in the replay](../dashboard_2026-12-18/focus.png)

The replay contains one hidden walker at 2.0 m. The first combined center misses by 6.49 m. The activity score concerns presence, not position. The screenshot uses a single stop and tracker memory. The offline results below use three stops without tracker overrides.

## Study

The new three-seed neural cell ranker learns from T12 logits, scan prior, validity, radio features and robot and transmitter distances. It uses 24 training buildings. An eight-building validation set and a 24-building test set reuse T12 splits. Earlier test results were known. Targets and frozen T12 heatmaps exactly match saved T12 predictions. No fresh confirmation or hardware test was performed.

Standalone third-stop results for 192 hidden walks, unweighted. Area is geometric, including potentially obstructed space. Each ranked set is capped at 70% of the corresponding T12 sector area in 0.36 m² cells.

| Method | Mean area | Containment | Validation containment |
|---|---:|---:|---:|
| T12 sector | 34.85 m² | 54.69% | 62.50% |
| T12 priority | 24.20 m² | 54.69% | 62.50% |
| T13 priority | 24.20 m² | 54.17% | 54.69% |

T12 priority recovered 28 misses and lost 28 existing hits. Its paired building bootstrap 95% interval against the sector spans −8.85 to +9.38 percentage points. The union contained 133 of 192 walkers, with greater area. T13 versus T12 priority spans −5.21 to +4.17 points. No reliable improvement was shown.

First choice within 2 m rose from 32.81% to 34.38% with T13, median error fell from 3.03 to 2.92 m and P90 worsened from 7.32 to 7.36 m. These secondary changes do not justify promotion. No empty missions, detection failures or stationary people were evaluated.

Run `python -B simulation/v6next/t13_focus.py` with the original feature caches. Outputs and plan are in `slam_out/v6_next/transfer_13`. Use `python -B simulation/v6next/verify_dashboard.py` for the UI replay.

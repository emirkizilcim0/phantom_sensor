Active sensing: 8 held-out scenarios (Area_1 and Area_5, seeds 101-108), 150 s each, scored on scans where the person is hidden.

| Policy | Hidden person found | Median error | Heatmap 80% area | True position inside 80% area | Moves |
|---|---|---|---|---|---|
| stay (park and sense) | 60% | 1.74 m | 116 m2 | 77% | 0 |
| random stops | 49% | 1.88 m | 71 m2 | 80% | 32 |
| active (information gain) | 62% | 1.15 m | 41 m2 | 74% | 22 |

Per scenario: active found more than stay in 5/8 and more than random in 5/8.
Active minus stay, found: +2.4 points, 95% bootstrap interval [-9.9, +14.4] (not significant with 8 scenarios).

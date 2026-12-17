Benchmark: 14 held-out runs (7 missions x 2 LiDAR bodies); mean [95% interval]

| Metric | v1 (before) | v3 (2500 steps) | v3 long (5000 steps) |
|---|---|---|---|
| Person found when present (higher is better) | 69% [64%-74%] | 68% [59%-76%] | 70% [60%-79%] |
| Person reported when nobody (lower is better) | 20% [17%-25%] | 11% [7%-16%] | 12% [9%-16%] |
| Presence balanced accuracy (higher is better) | 74% [71%-78%] | 78% [73%-83%] | 79% [74%-84%] |
| Visible (LoS) person reported (higher is better) | 98% [97%-99%] | 97% [96%-98%] | 99% [98%-99%] |
| Status correct (none/LoS/NLoS, class-balanced) (higher is better) | 68% [67%-70%] | 73% [71%-74%] | 75% [72%-78%] |
| LoS position error, median (m) (lower is better) | 0.04 [0.04-0.04] | 0.04 [0.04-0.05] | 0.04 [0.04-0.04] |
| NLoS position error, median (m) (lower is better) | 2.16 [1.76-2.50] | 2.72 [2.11-3.38] | 2.13 [1.71-2.49] |
| NLoS within 2 m (higher is better) | 49% [44%-56%] | 43% [35%-51%] | 50% [44%-58%] |
| LoS/NLoS accuracy (person present) (higher is better) | 92% [89%-94%] | 89% [83%-94%] | 94% [92%-96%] |
| Hidden person called LoS (lower is better) | 16% [10%-22%] | 22% [11%-34%] | 11% [6%-16%] |

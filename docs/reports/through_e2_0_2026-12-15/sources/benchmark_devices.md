Benchmark with devices: 14 held-out runs; mean [95% interval]

| Metric | before (v2 Wi-Fi, no bands), no device | before (v2 Wi-Fi, no bands), device at every stop | after (v3 Wi-Fi, frequency bands), no device | after (v3 Wi-Fi, frequency bands), device at every stop |
|---|---|---|---|---|
| Person found while the Wi-Fi senses (higher is better) | 71% | 75% | 73% | 69% |
| Reported when nobody is there, while the Wi-Fi senses (lower is better) | 4% | 18% | 11% | 7% |
| Person found when present (higher is better) | 70% [61%-79%] | 71% [61%-80%] | 71% [61%-79%] | 69% [60%-78%] |
| Person reported when nobody (lower is better) | 12% [8%-16%] | 19% [14%-23%] | 15% [11%-20%] | 13% [9%-18%] |
| Presence balanced accuracy (higher is better) | 79% [74%-84%] | 76% [71%-81%] | 78% [73%-83%] | 78% [73%-83%] |
| Visible (LoS) person reported (higher is better) | 99% [98%-99%] | 99% [98%-99%] | 97% [96%-98%] | 97% [96%-98%] |
| Status correct (none/LoS/NLoS, class-balanced) (higher is better) | 75% [72%-78%] | 73% [71%-76%] | 75% [72%-78%] | 74% [71%-78%] |
| LoS position error, median (m) (lower is better) | 0.04 m [0.04 m-0.04 m] | 0.04 m [0.04 m-0.04 m] | 0.04 m [0.04 m-0.04 m] | 0.04 m [0.04 m-0.04 m] |
| NLoS position error, median (m) (lower is better) | 2.13 m [1.71 m-2.53 m] | 2.18 m [1.74 m-2.61 m] | 2.07 m [1.64 m-2.47 m] | 2.11 m [1.66 m-2.50 m] |
| NLoS within 2 m (higher is better) | 50% [43%-58%] | 50% [44%-58%] | 51% [45%-58%] | 51% [44%-59%] |
| LoS/NLoS accuracy (person present) (higher is better) | 94% [92%-96%] | 94% [91%-96%] | 95% [93%-96%] | 94% [92%-96%] |
| Hidden person called LoS (lower is better) | 11% [6%-16%] | 11% [6%-16%] | 10% [6%-14%] | 10% [6%-15%] |

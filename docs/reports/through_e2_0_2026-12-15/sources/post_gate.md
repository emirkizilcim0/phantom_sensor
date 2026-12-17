| Set | Metric | Installed system | With post-processing |
|---|---|---|---|
| held-out, no device | Person found when present | 76% | 75% |
| held-out, no device | Person reported when nobody | 15% | 15% |
| held-out, no device | Presence balanced accuracy | 80% | 80% |
| held-out, no device | Visible (LoS) person reported | 98% | 98% |
| held-out, no device | Status correct (none/LoS/NLoS, class-balanced) | 78% | 78% |
| held-out, no device | LoS position error, median (m) | 0.04 m | 0.04 m |
| held-out, no device | NLoS position error, median (m) | 1.96 m | 1.89 m |
| held-out, no device | NLoS within 2 m | 52% | 53% |
| held-out, no device | LoS/NLoS accuracy (person present) | 95% | 96% |
| held-out, no device | Hidden person called LoS | 9% | 6% |
| held-out, no device | Hidden person: right room | 68% | 71% |
| held-out, no device | Any person: right room | 83% | 84% |
| held-out, device at every stop | Person found when present | 74% | 74% |
| held-out, device at every stop | Person reported when nobody | 15% | 14% |
| held-out, device at every stop | Presence balanced accuracy | 80% | 80% |
| held-out, device at every stop | Visible (LoS) person reported | 98% | 98% |
| held-out, device at every stop | Status correct (none/LoS/NLoS, class-balanced) | 77% | 77% |
| held-out, device at every stop | LoS position error, median (m) | 0.04 m | 0.04 m |
| held-out, device at every stop | NLoS position error, median (m) | 1.94 m | 1.89 m |
| held-out, device at every stop | NLoS within 2 m | 52% | 54% |
| held-out, device at every stop | LoS/NLoS accuracy (person present) | 95% | 96% |
| held-out, device at every stop | Hidden person called LoS | 9% | 6% |
| held-out, device at every stop | Hidden person: right room | 67% | 69% |
| held-out, device at every stop | Any person: right room | 83% | 84% |
| unseen building (Area_6) | Person found when present | 64% | 65% |
| unseen building (Area_6) | Person reported when nobody | 18% | 17% |
| unseen building (Area_6) | Presence balanced accuracy | 73% | 74% |
| unseen building (Area_6) | Visible (LoS) person reported | 98% | 98% |
| unseen building (Area_6) | Status correct (none/LoS/NLoS, class-balanced) | 76% | 76% |
| unseen building (Area_6) | LoS position error, median (m) | 0.04 m | 0.04 m |
| unseen building (Area_6) | NLoS position error, median (m) | 2.21 m | 1.99 m |
| unseen building (Area_6) | NLoS within 2 m | 47% | 50% |
| unseen building (Area_6) | LoS/NLoS accuracy (person present) | 97% | 98% |
| unseen building (Area_6) | Hidden person called LoS | 3% | 2% |
| unseen building (Area_6) | Hidden person: right room | 56% | 57% |
| unseen building (Area_6) | Any person: right room | 68% | 69% |

Chosen on validation: {'loc': 's2', 'pres': 's1+s2+s3', 'lam': 1.0, 'blur': 4.0, 'radius': 1.5, 'ema': 1.0}, rule {'threshold': 0.59, 'visible_report': 1.01, 'found': 0.7195640845555992, 'false': 0.09934360616255238}
Decision: **install post-processing** (total gain +0.090; worse: none)

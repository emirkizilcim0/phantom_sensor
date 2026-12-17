| Set | Metric | Installed system | With post-processing |
|---|---|---|---|
| held-out, no device | Person found when present | 75% | 77% |
| held-out, no device | Person reported when nobody | 15% | 15% |
| held-out, no device | Presence balanced accuracy | 80% | 81% |
| held-out, no device | Visible (LoS) person reported | 98% | 98% |
| held-out, no device | Status correct (none/LoS/NLoS, class-balanced) | 78% | 78% |
| held-out, no device | LoS position error, median (m) | 0.04 m | 0.04 m |
| held-out, no device | NLoS position error, median (m) | 1.89 m | 1.90 m |
| held-out, no device | NLoS within 2 m | 53% | 55% |
| held-out, no device | LoS/NLoS accuracy (person present) | 96% | 96% |
| held-out, no device | Hidden person called LoS | 6% | 7% |
| held-out, no device | Hidden person: right room | 71% | 71% |
| held-out, no device | Any person: right room | 84% | 85% |
| held-out, no device | False report, person gone >= 4 s | 7% | 8% |
| held-out, device at every stop | Person found when present | 74% | 75% |
| held-out, device at every stop | Person reported when nobody | 14% | 15% |
| held-out, device at every stop | Presence balanced accuracy | 80% | 80% |
| held-out, device at every stop | Visible (LoS) person reported | 98% | 98% |
| held-out, device at every stop | Status correct (none/LoS/NLoS, class-balanced) | 77% | 77% |
| held-out, device at every stop | LoS position error, median (m) | 0.04 m | 0.04 m |
| held-out, device at every stop | NLoS position error, median (m) | 1.89 m | 1.92 m |
| held-out, device at every stop | NLoS within 2 m | 54% | 55% |
| held-out, device at every stop | LoS/NLoS accuracy (person present) | 96% | 96% |
| held-out, device at every stop | Hidden person called LoS | 6% | 7% |
| held-out, device at every stop | Hidden person: right room | 69% | 70% |
| held-out, device at every stop | Any person: right room | 84% | 84% |
| held-out, device at every stop | False report, person gone >= 4 s | 6% | 8% |
| unseen building (Area_6) | Person found when present | 65% | 67% |
| unseen building (Area_6) | Person reported when nobody | 17% | 22% |
| unseen building (Area_6) | Presence balanced accuracy | 74% | 73% |
| unseen building (Area_6) | Visible (LoS) person reported | 98% | 98% |
| unseen building (Area_6) | Status correct (none/LoS/NLoS, class-balanced) | 76% | 76% |
| unseen building (Area_6) | LoS position error, median (m) | 0.04 m | 0.04 m |
| unseen building (Area_6) | NLoS position error, median (m) | 1.99 m | 2.08 m |
| unseen building (Area_6) | NLoS within 2 m | 50% | 49% |
| unseen building (Area_6) | LoS/NLoS accuracy (person present) | 98% | 98% |
| unseen building (Area_6) | Hidden person called LoS | 2% | 2% |
| unseen building (Area_6) | Hidden person: right room | 57% | 57% |
| unseen building (Area_6) | Any person: right room | 69% | 69% |
| unseen building (Area_6) | False report, person gone >= 4 s | 8% | 10% |

Chosen on validation: {'loc': 'seeds+installed', 'pres': 'installed', 'lam': 1.0, 'blur': 4.0, 'radius': 1.5, 'ema': 1.0}, rule {'threshold': 0.58, 'visible_report': 1.01, 'found': 0.7385300664037509, 'false': 0.09599755149738558}
Decision: **keep current system** (total gain -0.034; worse: ['unseen building (Area_6): false 0.172 -> 0.219'])

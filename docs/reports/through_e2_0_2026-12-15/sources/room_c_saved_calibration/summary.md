# Unseen-room benchmark

| Pipeline | Human recall | F1 | Robot-only called human | Empty called human | Human+robot recall | Detector alone: robot FA | Top-1 cell | Top-3 cell | FA episodes/min | Entry delay |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pose_erm | 100.0% | 1.000 | 0.0% | 0.0% | - | 0.0% | 10.2% | 30.6% | 2.71 | 0.62 s |
| pose_erm_survey | 100.0% | 1.000 | 0.0% | 0.0% | - | 0.0% | 10.2% | 30.6% | 2.71 | 0.75 s |

Random-guess grid baseline (free 1 m cells): top-1 1.7%, top-3 5.1%.

### Per test room

| Room | Pipeline | Recall | F1 | Robot-only called human | Top-1 | Top-3 |
|---|---|---:|---:|---:|---:|---:|
| room_c/test_seed_331 | pose_erm | 100.0% | 1.000 | 0.0% | 10.2% | 30.6% |
| room_c/test_seed_331 | pose_erm_survey | 100.0% | 1.000 | 0.0% | 10.2% | 30.6% |

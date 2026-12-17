# Unseen-room benchmark

| Pipeline | Human recall | F1 | Robot-only called human | Empty called human | Human+robot recall | Detector alone: robot FA | Top-1 cell | Top-3 cell | FA episodes/min | Entry delay |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pose_erm | 100.0% | 0.977 | 9.6% | 0.0% | 100.0% | 10.5% | 25.9% | 60.6% | 3.78 | 0.75 s |
| pose_erm_survey | 99.3% | 0.988 | 3.2% | 0.0% | 98.0% | 4.7% | 25.9% | 60.6% | 3.78 | 0.75 s |

Random-guess grid baseline (free 1 m cells): top-1 5.3%, top-3 15.8%.

### Per test room

| Room | Pipeline | Recall | F1 | Robot-only called human | Top-1 | Top-3 |
|---|---|---:|---:|---:|---:|---:|
| new_room/test_seed_251 | pose_erm | 100.0% | 1.000 | 0.0% | 31.6% | 59.2% |
| new_room/test_seed_251 | pose_erm_survey | 100.0% | 1.000 | 0.0% | 31.6% | 59.2% |
| room_c/test_seed_317 | pose_erm | 100.0% | 0.929 | 30.6% | 32.7% | 60.2% |
| room_c/test_seed_317 | pose_erm_survey | 100.0% | 0.947 | 22.4% | 32.7% | 60.2% |
| room_c/test_seed_331 | pose_erm | 100.0% | 1.000 | 0.0% | 23.5% | 68.4% |
| room_c/test_seed_331 | pose_erm_survey | 100.0% | 1.000 | 0.0% | 23.5% | 68.4% |
| heldout_rooms/layout_101_seed_5101 | pose_erm | 100.0% | 0.990 | 4.1% | 23.5% | 70.4% |
| heldout_rooms/layout_101_seed_5101 | pose_erm_survey | 100.0% | 1.000 | 0.0% | 23.5% | 70.4% |
| heldout_rooms/layout_102_seed_5102 | pose_erm | 100.0% | 0.933 | 28.6% | 40.8% | 77.6% |
| heldout_rooms/layout_102_seed_5102 | pose_erm_survey | 94.9% | 0.974 | 0.0% | 40.8% | 77.6% |
| heldout_rooms/layout_103_seed_5103 | pose_erm | 100.0% | 0.990 | 4.1% | 23.5% | 57.1% |
| heldout_rooms/layout_103_seed_5103 | pose_erm_survey | 100.0% | 1.000 | 0.0% | 23.5% | 57.1% |
| heldout_rooms/layout_104_seed_5104 | pose_erm | 100.0% | 1.000 | 0.0% | 6.1% | 31.6% |
| heldout_rooms/layout_104_seed_5104 | pose_erm_survey | 100.0% | 1.000 | 0.0% | 6.1% | 31.6% |

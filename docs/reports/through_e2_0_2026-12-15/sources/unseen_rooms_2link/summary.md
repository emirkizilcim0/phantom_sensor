# Unseen-room benchmark

| Pipeline | Human recall | F1 | Robot-only called human | Empty called human | Human+robot recall | Detector alone: robot FA | Top-1 cell | Top-3 cell | FA episodes/min | Entry delay |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| room_a_frozen | 89.2% | 0.811 | 61.5% | 0.0% | 84.9% | 76.1% | 6.7% | 15.5% | 4.49 | 0.62 s |
| pose_erm | 100.0% | 0.909 | 39.9% | 0.0% | 100.0% | 39.1% | 4.4% | 22.0% | 5.20 | 0.75 s |

Random-guess grid baseline (free 1 m cells): top-1 1.6%, top-3 4.7%.

### Per test room

| Room | Pipeline | Recall | F1 | Robot-only called human | Top-1 | Top-3 |
|---|---|---:|---:|---:|---:|---:|
| new_room/test_seed_251 | room_a_frozen | 48.0% | 0.648 | 0.0% | 0.0% | 8.2% |
| new_room/test_seed_251 | pose_erm | 100.0% | 1.000 | 0.0% | 3.1% | 20.4% |
| room_c/test_seed_317 | room_a_frozen | 100.0% | 0.800 | 100.0% | 5.1% | 6.1% |
| room_c/test_seed_317 | pose_erm | 100.0% | 0.863 | 63.3% | 2.0% | 16.3% |
| room_c/test_seed_331 | room_a_frozen | 100.0% | 0.807 | 95.9% | 9.2% | 19.4% |
| room_c/test_seed_331 | pose_erm | 100.0% | 0.845 | 73.5% | 3.1% | 15.3% |
| heldout_rooms/layout_101_seed_5101 | room_a_frozen | 98.0% | 0.914 | 32.7% | 4.1% | 12.2% |
| heldout_rooms/layout_101_seed_5101 | pose_erm | 100.0% | 1.000 | 0.0% | 2.0% | 20.4% |
| heldout_rooms/layout_102_seed_5102 | room_a_frozen | 100.0% | 0.899 | 44.9% | 6.1% | 16.3% |
| heldout_rooms/layout_102_seed_5102 | pose_erm | 100.0% | 0.899 | 44.9% | 13.3% | 42.9% |
| heldout_rooms/layout_103_seed_5103 | room_a_frozen | 100.0% | 0.800 | 100.0% | 15.3% | 28.6% |
| heldout_rooms/layout_103_seed_5103 | pose_erm | 100.0% | 0.838 | 77.6% | 1.0% | 21.4% |
| heldout_rooms/layout_104_seed_5104 | room_a_frozen | 78.6% | 0.759 | 57.1% | 7.1% | 17.3% |
| heldout_rooms/layout_104_seed_5104 | pose_erm | 100.0% | 0.951 | 20.4% | 6.1% | 17.3% |

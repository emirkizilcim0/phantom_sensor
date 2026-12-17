# Unseen-room benchmark

| Pipeline | Human recall | F1 | Robot-only called human | Empty called human | Human+robot recall | Detector alone: robot FA | Top-1 cell | Top-3 cell | FA episodes/min | Entry delay |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| room_a_frozen | 89.2% | 0.811 | 61.5% | 0.0% | 84.9% | 76.1% | 6.7% | 15.5% | 4.49 | 0.62 s |
| erm | 100.0% | 0.966 | 14.3% | 0.0% | 100.0% | 12.8% | 10.6% | 25.2% | 4.73 | 1.12 s |
| erm_tta | 100.0% | 0.972 | 11.4% | 0.0% | 100.0% | 12.5% | 10.6% | 25.2% | 4.73 | 1.12 s |
| adversarial | 100.0% | 0.955 | 18.7% | 0.0% | 100.0% | 17.8% | 10.6% | 25.2% | 4.26 | 1.00 s |
| adversarial_tta | 100.0% | 0.956 | 18.4% | 0.0% | 100.0% | 16.6% | 10.6% | 25.2% | 4.26 | 1.00 s |
| adversarial_datta | 100.0% | 0.959 | 16.9% | 0.0% | 100.0% | 16.3% | 10.6% | 25.2% | 4.49 | 1.00 s |
| pose_erm | 100.0% | 0.977 | 9.6% | 0.0% | 100.0% | 10.5% | 10.6% | 25.2% | 3.78 | 0.75 s |
| pose_erm_tta | 100.0% | 0.978 | 9.0% | 0.0% | 100.0% | 10.5% | 10.6% | 25.2% | 3.78 | 0.88 s |
| pose_adversarial | 100.0% | 0.982 | 7.3% | 0.0% | 100.0% | 10.5% | 10.6% | 25.2% | 4.02 | 0.75 s |
| pose_erm_survey | 99.3% | 0.988 | 3.2% | 0.0% | 98.0% | 4.7% | 10.6% | 25.2% | 3.78 | 0.75 s |

Random-guess grid baseline (free 1 m cells): top-1 1.6%, top-3 4.7%.

### Per test room

| Room | Pipeline | Recall | F1 | Robot-only called human | Top-1 | Top-3 |
|---|---|---:|---:|---:|---:|---:|
| new_room/test_seed_251 | room_a_frozen | 48.0% | 0.648 | 0.0% | 0.0% | 8.2% |
| new_room/test_seed_251 | erm | 100.0% | 1.000 | 0.0% | 6.1% | 19.4% |
| new_room/test_seed_251 | erm_tta | 100.0% | 1.000 | 0.0% | 6.1% | 19.4% |
| new_room/test_seed_251 | adversarial | 100.0% | 1.000 | 0.0% | 6.1% | 19.4% |
| new_room/test_seed_251 | adversarial_tta | 100.0% | 1.000 | 0.0% | 6.1% | 19.4% |
| new_room/test_seed_251 | adversarial_datta | 100.0% | 1.000 | 0.0% | 6.1% | 19.4% |
| new_room/test_seed_251 | pose_erm | 100.0% | 1.000 | 0.0% | 6.1% | 19.4% |
| new_room/test_seed_251 | pose_erm_tta | 100.0% | 1.000 | 0.0% | 6.1% | 19.4% |
| new_room/test_seed_251 | pose_adversarial | 100.0% | 1.000 | 0.0% | 6.1% | 19.4% |
| new_room/test_seed_251 | pose_erm_survey | 100.0% | 1.000 | 0.0% | 6.1% | 19.4% |
| room_c/test_seed_317 | room_a_frozen | 100.0% | 0.800 | 100.0% | 5.1% | 6.1% |
| room_c/test_seed_317 | erm | 100.0% | 0.929 | 30.6% | 19.4% | 28.6% |
| room_c/test_seed_317 | erm_tta | 100.0% | 0.951 | 20.4% | 19.4% | 28.6% |
| room_c/test_seed_317 | adversarial | 100.0% | 0.929 | 30.6% | 19.4% | 28.6% |
| room_c/test_seed_317 | adversarial_tta | 100.0% | 0.929 | 30.6% | 19.4% | 28.6% |
| room_c/test_seed_317 | adversarial_datta | 100.0% | 0.938 | 26.5% | 19.4% | 28.6% |
| room_c/test_seed_317 | pose_erm | 100.0% | 0.929 | 30.6% | 19.4% | 28.6% |
| room_c/test_seed_317 | pose_erm_tta | 100.0% | 0.929 | 30.6% | 19.4% | 28.6% |
| room_c/test_seed_317 | pose_adversarial | 100.0% | 0.966 | 14.3% | 19.4% | 28.6% |
| room_c/test_seed_317 | pose_erm_survey | 100.0% | 0.947 | 22.4% | 19.4% | 28.6% |
| room_c/test_seed_331 | room_a_frozen | 100.0% | 0.807 | 95.9% | 9.2% | 19.4% |
| room_c/test_seed_331 | erm | 100.0% | 0.966 | 14.3% | 10.2% | 30.6% |
| room_c/test_seed_331 | erm_tta | 100.0% | 0.970 | 12.2% | 10.2% | 30.6% |
| room_c/test_seed_331 | adversarial | 100.0% | 0.951 | 20.4% | 10.2% | 30.6% |
| room_c/test_seed_331 | adversarial_tta | 100.0% | 0.951 | 20.4% | 10.2% | 30.6% |
| room_c/test_seed_331 | adversarial_datta | 100.0% | 0.956 | 18.4% | 10.2% | 30.6% |
| room_c/test_seed_331 | pose_erm | 100.0% | 1.000 | 0.0% | 10.2% | 30.6% |
| room_c/test_seed_331 | pose_erm_tta | 100.0% | 1.000 | 0.0% | 10.2% | 30.6% |
| room_c/test_seed_331 | pose_adversarial | 100.0% | 1.000 | 0.0% | 10.2% | 30.6% |
| room_c/test_seed_331 | pose_erm_survey | 100.0% | 1.000 | 0.0% | 10.2% | 30.6% |
| heldout_rooms/layout_101_seed_5101 | room_a_frozen | 98.0% | 0.914 | 32.7% | 4.1% | 12.2% |
| heldout_rooms/layout_101_seed_5101 | erm | 100.0% | 1.000 | 0.0% | 11.2% | 24.5% |
| heldout_rooms/layout_101_seed_5101 | erm_tta | 100.0% | 1.000 | 0.0% | 11.2% | 24.5% |
| heldout_rooms/layout_101_seed_5101 | adversarial | 100.0% | 0.995 | 2.0% | 11.2% | 24.5% |
| heldout_rooms/layout_101_seed_5101 | adversarial_tta | 100.0% | 0.995 | 2.0% | 11.2% | 24.5% |
| heldout_rooms/layout_101_seed_5101 | adversarial_datta | 100.0% | 0.995 | 2.0% | 11.2% | 24.5% |
| heldout_rooms/layout_101_seed_5101 | pose_erm | 100.0% | 0.990 | 4.1% | 11.2% | 24.5% |
| heldout_rooms/layout_101_seed_5101 | pose_erm_tta | 100.0% | 0.990 | 4.1% | 11.2% | 24.5% |
| heldout_rooms/layout_101_seed_5101 | pose_adversarial | 100.0% | 0.990 | 4.1% | 11.2% | 24.5% |
| heldout_rooms/layout_101_seed_5101 | pose_erm_survey | 100.0% | 1.000 | 0.0% | 11.2% | 24.5% |
| heldout_rooms/layout_102_seed_5102 | room_a_frozen | 100.0% | 0.899 | 44.9% | 6.1% | 16.3% |
| heldout_rooms/layout_102_seed_5102 | erm | 100.0% | 0.966 | 14.3% | 14.3% | 42.9% |
| heldout_rooms/layout_102_seed_5102 | erm_tta | 100.0% | 0.975 | 10.2% | 14.3% | 42.9% |
| heldout_rooms/layout_102_seed_5102 | adversarial | 100.0% | 0.942 | 24.5% | 14.3% | 42.9% |
| heldout_rooms/layout_102_seed_5102 | adversarial_tta | 100.0% | 0.942 | 24.5% | 14.3% | 42.9% |
| heldout_rooms/layout_102_seed_5102 | adversarial_datta | 100.0% | 0.947 | 22.4% | 14.3% | 42.9% |
| heldout_rooms/layout_102_seed_5102 | pose_erm | 100.0% | 0.933 | 28.6% | 14.3% | 42.9% |
| heldout_rooms/layout_102_seed_5102 | pose_erm_tta | 100.0% | 0.942 | 24.5% | 14.3% | 42.9% |
| heldout_rooms/layout_102_seed_5102 | pose_adversarial | 100.0% | 0.938 | 26.5% | 14.3% | 42.9% |
| heldout_rooms/layout_102_seed_5102 | pose_erm_survey | 94.9% | 0.974 | 0.0% | 14.3% | 42.9% |
| heldout_rooms/layout_103_seed_5103 | room_a_frozen | 100.0% | 0.800 | 100.0% | 15.3% | 28.6% |
| heldout_rooms/layout_103_seed_5103 | erm | 100.0% | 0.907 | 40.8% | 12.2% | 25.5% |
| heldout_rooms/layout_103_seed_5103 | erm_tta | 100.0% | 0.916 | 36.7% | 12.2% | 25.5% |
| heldout_rooms/layout_103_seed_5103 | adversarial | 100.0% | 0.883 | 53.1% | 12.2% | 25.5% |
| heldout_rooms/layout_103_seed_5103 | adversarial_tta | 100.0% | 0.887 | 51.0% | 12.2% | 25.5% |
| heldout_rooms/layout_103_seed_5103 | adversarial_datta | 100.0% | 0.891 | 49.0% | 12.2% | 25.5% |
| heldout_rooms/layout_103_seed_5103 | pose_erm | 100.0% | 0.990 | 4.1% | 12.2% | 25.5% |
| heldout_rooms/layout_103_seed_5103 | pose_erm_tta | 100.0% | 0.990 | 4.1% | 12.2% | 25.5% |
| heldout_rooms/layout_103_seed_5103 | pose_adversarial | 100.0% | 0.985 | 6.1% | 12.2% | 25.5% |
| heldout_rooms/layout_103_seed_5103 | pose_erm_survey | 100.0% | 1.000 | 0.0% | 12.2% | 25.5% |
| heldout_rooms/layout_104_seed_5104 | room_a_frozen | 78.6% | 0.759 | 57.1% | 7.1% | 17.3% |
| heldout_rooms/layout_104_seed_5104 | erm | 100.0% | 1.000 | 0.0% | 1.0% | 5.1% |
| heldout_rooms/layout_104_seed_5104 | erm_tta | 100.0% | 1.000 | 0.0% | 1.0% | 5.1% |
| heldout_rooms/layout_104_seed_5104 | adversarial | 100.0% | 1.000 | 0.0% | 1.0% | 5.1% |
| heldout_rooms/layout_104_seed_5104 | adversarial_tta | 100.0% | 1.000 | 0.0% | 1.0% | 5.1% |
| heldout_rooms/layout_104_seed_5104 | adversarial_datta | 100.0% | 1.000 | 0.0% | 1.0% | 5.1% |
| heldout_rooms/layout_104_seed_5104 | pose_erm | 100.0% | 1.000 | 0.0% | 1.0% | 5.1% |
| heldout_rooms/layout_104_seed_5104 | pose_erm_tta | 100.0% | 1.000 | 0.0% | 1.0% | 5.1% |
| heldout_rooms/layout_104_seed_5104 | pose_adversarial | 100.0% | 1.000 | 0.0% | 1.0% | 5.1% |
| heldout_rooms/layout_104_seed_5104 | pose_erm_survey | 100.0% | 1.000 | 0.0% | 1.0% | 5.1% |

### held-out, no device

| Measure | Both sensors (installed) | No Wi-Fi, same networks | No LiDAR person sensing, same networks | No Wi-Fi, retrained | No LiDAR person sensing, retrained |
|---|---|---|---|---|---|
| Person found | 75% | 62% | 46% | 63% | 48% |
| False alarm | 14% | 14% | 15% | 14% | 16% |
| False alarm, gone >= 4 s | 8% | 11% | 5% | 10% | 6% |
| Presence balanced accuracy | 81% | 74% | 66% | 74% | 66% |
| Status correct | 78% | 69% | 42% | 69% | 47% |
| Visible person reported | 98% | 97% | 53% | 95% | 55% |
| Visible person error (m) | 0.04 m | 0.04 m | 3.38 m | 0.04 m | 3.27 m |
| Hidden person error (m) | 1.85 m | 1.82 m | 4.04 m | 2.08 m | 4.19 m |
| Hidden within 2 m | 54% | 54% | 19% | 51% | 20% |
| LoS/NLoS correct | 97% | 96% | 52% | 96% | 48% |
| Hidden called visible | 5% | 5% | 0% | 5% | 90% |
| Hidden person right room | 72% | 70% | 44% | 60% | 45% |
| Any person right room | 85% | 84% | 53% | 77% | 55% |

### held-out, device at every stop

| Measure | Both sensors (installed) | No Wi-Fi, same networks | No LiDAR person sensing, same networks | No Wi-Fi, retrained | No LiDAR person sensing, retrained |
|---|---|---|---|---|---|
| Person found | 74% | 62% | 44% | 63% | 45% |
| False alarm | 13% | 14% | 14% | 14% | 14% |
| False alarm, gone >= 4 s | 7% | 11% | 5% | 10% | 4% |
| Presence balanced accuracy | 80% | 74% | 65% | 74% | 65% |
| Status correct | 77% | 69% | 41% | 69% | 46% |
| Visible person reported | 98% | 97% | 51% | 95% | 53% |
| Visible person error (m) | 0.04 m | 0.04 m | 3.43 m | 0.04 m | 3.28 m |
| Hidden person error (m) | 1.86 m | 1.82 m | 4.09 m | 2.08 m | 4.21 m |
| Hidden within 2 m | 54% | 54% | 19% | 51% | 20% |
| LoS/NLoS correct | 97% | 96% | 52% | 96% | 49% |
| Hidden called visible | 5% | 5% | 0% | 5% | 87% |
| Hidden person right room | 71% | 70% | 45% | 60% | 45% |
| Any person right room | 84% | 84% | 53% | 77% | 55% |

### unseen building (Area_6)

| Measure | Both sensors (installed) | No Wi-Fi, same networks | No LiDAR person sensing, same networks | No Wi-Fi, retrained | No LiDAR person sensing, retrained |
|---|---|---|---|---|---|
| Person found | 66% | 55% | 40% | 57% | 41% |
| False alarm | 18% | 16% | 12% | 20% | 14% |
| False alarm, gone >= 4 s | 8% | 12% | 4% | 13% | 5% |
| Presence balanced accuracy | 74% | 70% | 64% | 68% | 64% |
| Status correct | 76% | 72% | 42% | 71% | 45% |
| Visible person reported | 98% | 97% | 46% | 96% | 48% |
| Visible person error (m) | 0.04 m | 0.04 m | 2.53 m | 0.04 m | 2.43 m |
| Hidden person error (m) | 1.98 m | 2.05 m | 3.70 m | 2.55 m | 3.65 m |
| Hidden within 2 m | 50% | 50% | 23% | 43% | 22% |
| LoS/NLoS correct | 98% | 98% | 71% | 97% | 32% |
| Hidden called visible | 2% | 1% | 0% | 2% | 95% |
| Hidden person right room | 56% | 56% | 46% | 52% | 45% |
| Any person right room | 68% | 68% | 53% | 65% | 53% |

Alarm threshold of each variant chosen on validation (false alarms <= 10%): full 0.58, nowifi_tt 0.61, nolidar_tt 0.665, nowifi_ft 0.64, nolidar_ft 0.61

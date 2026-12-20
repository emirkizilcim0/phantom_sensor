# Transfer 15 • Completed
Both evaluations finished. RESUME.md is historical. No promotion. See slam_out/v6_next/transfer_15/test_report.json and secondary_report.json for all paired intervals. 40 fresh procedural buildings, 320 hidden walks, three stops. One rejected building had a LiDAR glimpse and was replaced before rendering.

|Model|Median m|P90 m|Over 6m|First hit|Any three|Clear centers|
|---|---:|---:|---:|---:|---:|---:|
|T12|2.95|7.43|24.7%|33.4%|67.2%|61.7%|
|T14|3.13|8.09|30%|38.4%|69.7%|59.9%|
|T15|3.16|7.13|20%|28.8%|55.3%|81%|
|Secondary|2.88|7.63|23.1%|34.1%|66.9%|68.1%|

Clearance improved but clear hits failed retention. Connected centers 74.3%. Adaptive cells covered 65.9% at 24.65 m² vs sector 59.4% at 32.86 m² and T14 cells 68.4% at equal budget. Warning flagged 41/64 large misses in 125 warnings. No fourth listen tested. All primary gates failed. Secondary exploratory only. Keep Pygame unchanged.

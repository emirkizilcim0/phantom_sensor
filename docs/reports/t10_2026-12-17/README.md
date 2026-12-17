# Transfer 10 decision · 17 December 2026

[Full evaluation](STUDY.md) · [All paired intervals](results.json) · [Per-building results](buildings.csv) · [Locked settings](lock.json)

**Keep the gated model as a simulation candidate for reducing large errors.** It achieved the clearance and P90 goals on 24 independent simulated buildings. The two coverage point estimates were within three percentage points of Transfer 09. Their intervals still allow losses above three points. No model has been installed.

- At more than 0.30 m of standing clearance, 64.0% of gated centres qualified versus 55.2% previously. The paired improvement was 8.82 points [2.71, 14.86]. A physically clear centre can still be unreachable.
- First-choice P90 fell from 7.88 to 7.36 m. The paired change was −0.51 m [−0.98, −0.31]. Errors above 6 m fell from 116 to 100 out of 480 observations.
- Holding the decoder fixed, the learned gate reduced P90 by 0.35 m [0.03, 0.73] against unrestricted Wi-Fi. Unrestricted Wi-Fi had slightly higher first and any-region hit rates. A second bootstrap using 5,000 draws and a different seed reproduced both P90 intervals to within 0.02 m.
- Against the new scan-only decoder, gated Wi-Fi improved first-choice accuracy by 7.90 points [3.91, 12.02] and three-region coverage by 7.12 points [2.98, 11.14]. The scan-only decoder had similar P90. These are paired, unadjusted comparisons in a single simulated walking study.
- The gated model got a clear centre within 2 m on 43.4% of cases versus 38.9% previously. The interval includes zero. Never send the robot to one of these centres without navigation checks.

The clearance and error tradeoff warrants an optional simulator comparison before changing defaults. Evaluate any later tuning on separate layouts. The 24 buildings are now historical test data.

# Transfer 07 · Simulation decision · 17 December 2026

**Both adoption tests failed.** The interactive Pygame defaults remain unchanged. [Continuation prompt](CLAUDE_HANDOFF.md) · [Frozen rules](rules.txt) · [Validation](validation.json) · [Test](test.json) · [Channel diagnostics](audit.json)

The experiment used the 24 training and eight validation layouts from T6 and twelve new procedural buildings, Walk6_401–412, with distinct layout fingerprints checked against T6. Each building contributed six hidden walks. The model used one noisy scan at the stationary receiver, the registered Tx and the last four seconds of amplitude at 100 Hz. The target was the walker's position at the last packet. All trials contained someone. Presence, live SLAM, tracking and end-to-end performance were outside this test.

| Regional search method | Median first error | Within 2 m |
|---|---:|---:|
| Scan-based T4 | 4.08 m | 17/72 |
| Learned geometry scorer | 4.65 m | 13/72 |
| Learned Wi-Fi scorer | 3.73 m | 16/72 |
| Five within-room CSI shifts averaged | — | 16.4% |

Wi-Fi's median was 0.35 m lower than T4, but its hit rate was 1.4 points lower, paired 95% building-bootstrap interval −6.9 to +4.2 points. Its gain over shifted signals was 5.8 points, interval −0.3 to +13.3. This leaves a possible weak cue, insufficient for adoption. At least one of three regions covered 35/72. That number assumes choosing the closest with hindsight.

On validation, 120° was the narrowest cap losing at most five points against 150°. On test the mean displayed sector area fell from 36.05 to 28.84 m². Coverage fell from 38/72 to 30/72, a loss of 11.1 points, beyond the allowed five. These sectors were centred on the T4 proposal, independent of the Pygame tracker's presence gate.

## Physics and reproducibility

The research backend uses centre-line walls, depth ten, separate reciprocal and incident path traces and complex summation from a six-part tissue surrogate. Gait, heading, height, width, vertical motion and breathing vary. Positions are sampled at half-second anchors and translated between them at packet rate with overlapping cosine weights. The new model has one torso reference, simplified limb translations and no explicit body shadow term. It inherits unresolved physical-optics validation limitations. Its 2% receiver noise model is simulated. The static background is internal to synthesis. No empty trace or hidden location is a model input.

Three training rooms were also traced at one million rays. Median relative field change against 200k rays was 3.0%, P90 8.1%. These limited checks do not validate physical realism. The reported median body level was −29.5 dB relative to the background field. No matched legacy rendering was performed on these test walks, so the change attributable to the new simulator is unknown.

From the root, the scripts in simulation/v6next are t7_paths.py, t7_body.py, t7_experiment.py and t7_audit.py. They use the local T6 training assets, T3/T4 weights and existing H4-PO code. Results and checkpoints remain in slam_out/v6_next/transfer_07. The audit additionally requires the three saved high-ray pilot caches. Preserve them and use a new versioned directory for any changes. All jobs finished and no production weights were changed.

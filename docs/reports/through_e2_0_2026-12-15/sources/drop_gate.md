# Falling-vote rule (models/drop_gate.py)

Rule: v' = v - a * max(0, max(last k votes) - v). Chosen on validation (devices at 35% of stops), false alarms capped at 10%.

| Setting | Score | Found | False | False, person gone >= 4 s |
|---|---|---|---|---|
| off (installed system) | 0.4599 | 72.0% | 9.9% | 3.9% |
| k=3 (0.5 s), a=1.0 (best with rule) | 0.4520 | 71.2% | 9.8% | 3.8% |
| k=3, a=0.5 | 0.4502 | 71.0% | 9.3% | 3.7% |
| k=6 (1 s), a=0.5 | 0.4489 | 70.9% | 9.6% | 3.8% |
| k=11 (2 s), a=0.5 | 0.4392 | 69.9% | 9.7% | 3.8% |
| k=3, a=4.0 | 0.4305 | 69.0% | 9.9% | 4.5% |

Decision: **keep current system**. No setting beat "off" on validation, so the test set was not used.
Why: the vote also falls when a person is still present but walks behind a wall, so a falling vote is not
a reliable sign that the person left; the rule removed about as many true detections as false alarms.
The runtime supports the rule (TrackFilter drop_k / drop_a) but it stays off (not in post_filter.json).

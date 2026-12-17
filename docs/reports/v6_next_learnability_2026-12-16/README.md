# V6-next 2-D learnability positive control (16 Dec 2026)

**Both models pass**, using 390 GPU s of 600:
- simple CNN: median 0.155 m;
- V6 CSI encoder: median 0.134 m.

All swap and negative-control rules are met. This applies to a deliberately easy, AGC-robust 2-D cue only. Natural localization remains untested, and weaker cues remain unverified.

| document | content |
|---|---|
| [Results and decision](../../../slam_out/v6_next/learnability_2d/RESULTS_AND_DECISION.md) | preflight, holdout metrics, controls, swaps, verdicts |
| [Protocol](../../../slam_out/v6_next/learnability_2d/PROTOCOL.md) | frozen before results |
| [Next design (not launched)](../../../slam_out/v6_next/learnability_2d/NEXT_FAMILIAR_ROOM_DESIGN.md) | natural-CSI familiar-room localization |
| [Reproduction](../../../slam_out/v6_next/learnability_2d/REPRODUCTION.md) | commands, seeds |
| [GPU-B-lite erratum](../../../slam_out/v6_next/GPU_B_LITE_ERRATUM_2026-12-16.md) | corrected counts and statements |
| [Codex brief](AGC_2D_LEARNABILITY_PROMPT.md) | instructions |

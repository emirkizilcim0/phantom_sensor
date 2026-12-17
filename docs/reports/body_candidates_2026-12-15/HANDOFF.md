# Handoff for Claude · Body simulation

Historical v1 instructions. Use the [v2 handoff and clearance audit](v2/README.md) for new work.

**Continue the active E2 pilot unchanged.** The new meshes are independent candidates for a later study. This handoff authorizes no new GPU time, regeneration, training, installation, physical recording or sealed evaluation.

## Work split

Codex supplied the [geometry and motion generator](../../../simulation/body_candidate/phantom.py), [Scene6 adapter](../../../simulation/body_candidate/scene_adapter.py), [CPU checks](../../../simulation/body_candidate/cpu_check.py) and [exported meshes](README.md). Review the integration against your working solver version and return a proposed test matrix and cost estimate before launching any radio traces. Report integration problems in a separate review file so both implementations stay reproducible.

### CPU review first

1. Reproduce the five checks from the [implementation notes](../../../simulation/body_candidate/README.md). The scalar test verifies geometry only. Review the optional adapter's object IDs, vertex placement, material thickness, clock, velocity and trace shape. Preserve a copy of the E2 configuration and use separate scenes for these candidates.
2. Check collision clearance over the whole trajectory. The segmented mesh reaches 0.275 m from the anchor at rest. The existing 0.20 m LiDAR circle describes a horizontal section at scanner height. Intersect the candidate at the actual scanner height or bound it conservatively. Audit every scan, including travel, against the same trajectory used by the renderer. Repeat after rounding coordinates. Keep only fully hidden positions. No ground-truth input to the learned network.
3. Keep all new artifacts outside E1 and E2 pilot caches. Include the mesh and code hashes, material values, version, scene, orientation, anchor, motion, frequency, solver options, packet segment, ray count and seeds in new cache keys. Never reuse precomputed E measurements as though they had a new body.

### Proposed RF test after separate approval

1. Start in isolation with the previous 6 m link, both antennas at 1.2 m, and the body halfway between them. Yaw 90° places the chest broadside to an X-axis link. Compare a matched empty scene, E, G, the single sheet and the segmented mesh. Test the original receiver offsets and a second fixed heading. Include rays close to the joints. Use identical solver settings per comparison, including global diffraction. Record zero-path cases separately. Measure coherent channel response and path-power sums separately.
2. Change one factor at a time. Start static. Compare identical rigid motion across shapes. Then compare static and breathing-only segmented bodies over the same positions, with stationary feet. Replay the complete mission clock and do not restart phase at each stop. Keep the initial empty signal exclusively for numerical diagnosis.
3. Only if isolation is credible, propose a small paired comparison on weak and strong development links. Predeclare the earlier spatial convergence criteria, test independent seeds at each ray count and verify the high-ray reference itself. Use segments no longer than 0.1 s. Record sensitivity to segment length, repeatability, motion, wall interactions, cost and how often solutions have no paths. Do not tune materials to maximize localization.
4. Stop on unstable shadows or excessive cost. A surviving model still needs comparison with independent consenting real-world recordings. Hold off on model training and production changes until review.

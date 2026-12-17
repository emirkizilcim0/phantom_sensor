# Human radio geometry · Independent prototype

Historical v1 · [Archived v1 source](source_v1.zip) · [Claude review](CLAUDE_REVIEW.md) · [Revised v2 and clearance audit](v2/README.md)

15 December 2026 · CPU validation only · [Code and assumptions](../../../simulation/body_candidate/README.md) · [Claude handoff](HANDOFF.md)

![Scaled front views of a single surface and a segmented standing body, with an oblique view of the segmented mesh. Orange marks the moving thorax.](body_preview.png)

| Asset | Geometry | Intended comparison |
| --- | --- | --- |
| [Single surface OBJ](screen/body.obj) · [Dimensions](screen/body.json) | Connected, flat silhouette | Compare a single crossing with crossed plates |
| [Segmented OBJ](segmented/body.obj) · [Dimensions](segmented/body.json) | 16 closed sections, standing 1.72 m tall | Compare rigid whole-body motion with localized chest motion |

## Validation record

The five [CPU tests](../../../simulation/body_candidate/cpu_check.py) passed. They cover triangle orientation, closure and extent, non-overlap of the segmented parts, breathing displacement and continuity, scalar Mitsuba ray intersections, and the sequence of calls to a stub trace function. The preview uses the same vertices as the OBJ files.

The initial Sionna RT 2.2.0 LLVM trial reached the mesh checks once but exited unsuccessfully. A repeat aborted in Dr.Jit during directed-edge construction. The repeatable geometry tests use Mitsuba 3.9.1 in scalar CPU mode. The full Scene6 radio path remains unverified. No propagation scores, human localization gains or deployment claims follow from these tests.

## What belongs in the capstone report

This is a proposed change to the simulator. All E2 position-pilot scores belong to the original wood-box configuration E. Keep them separate from future runs with these meshes. Record candidate rejection as well as acceptance, including the effects of orientation, motion, ray count and solver seed.

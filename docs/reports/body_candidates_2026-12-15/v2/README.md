# Body candidates v2 and E2 clearance audit

15 December 2026 · CPU only · [Claude review](../CLAUDE_REVIEW.md) · [Code and reproduction](../../../../simulation/body_candidate/README.md) · [Original source](../source_v1.zip)

## Finding for the active E2 pilot

Keep the frozen analysis intact. The current **E box** intersects rendered walls or furniture in **6 of 96 development missions**, at 550 of 28,800 trace starts (1.91%). Four missions were new and two came from E1. These geometric intersections could change the simulated Wi-Fi channel. Their effect on model accuracy is unknown.

| Mission | Source | Wall | Furniture | Either of 300 trace starts |
| --- | --- | ---: | ---: | ---: |
| dev_22_P7 | New | 0 | 3 | 3 |
| dev_21_P4 | New | 0 | 124 | 124 |
| dev_11_P7 | New | 94 | 69 | 96 |
| dev_13_P3 | E1 | 71 | 197 | 268 |
| dev_13_P1 | New | 0 | 11 | 11 |
| proc_06_P6 | E1 | 48 | 0 | 48 |

Wall and furniture counts overlap. The [audit](../../../../simulation/body_candidate/clearance_audit.py) replays the development position manifest, original motion seeds and three 10 s windows at 10 packets per trace. It tests the unrotated 0.45 × 0.24 m E footprint against Scene6 centre-line segments and furniture rectangles. Both extend into the body’s height range. A separating-axis test and a separate Shapely intersection calculation agreed on all mission counts. Both use the same reconstructed geometry. This does not check live CUDA placements or every instant between traces. [Raw counts and flags](clearance_verified.json)

The new-position generator samples the centre and eight points on a 0.3 m ring in the occupancy map. That test cannot guarantee clearance for a translated box over the full trajectory in the rendered geometry. LiDAR visibility is a separate test.

**Requested follow-up for Claude** — Reproduce the six IDs independently. Preserve all 96 missions and the original primary score. Using saved out-of-fold predictions, also report the same comparisons on the 90 unflagged missions with original splits and paired room-level uncertainty. Label it exploratory. This omits affected evaluation cases only. Training and validation can still contain them. Do not silently reselect positions, retrain or regenerate.

## Revised simulation candidates

![Three standing Wi-Fi body geometries. Orange identifies the two moving regions.](body_preview.png)

| Candidate | Geometry | Use |
| --- | --- | --- |
| [SCR](screen/body.obj) | Single open surface | Orientation control |
| [S2](compact/body.obj) | Closed loft, 54 unique mesh edges | First low-complexity closed candidate |
| [S1](segmented/body.obj) | 16 overlapping closed parts | Rigid comparison, then a separate regional breathing study |

Eight CPU tests passed. The 15 intended joins overlap in projection by at least 6 mm. Mitsuba scalar rays hit the body in 90 of 90 checks across these joins, three heights and two breathing extrema. This samples the seams in one direction. Overlapping parts still have internal faces. S2 avoids those faces. Mesh edge counts do not predict how many wedges the solver samples.

All three use G's material values (52.7, 1.74 S/m) and a 2 mm floor lift. The segmented chest and abdomen can move with a seeded mission-specific breathing pattern. Keep breathing disabled for rigid comparisons using the original motion track. The adapter checks swept part bounds before tracing. At 0° and 90°, respectively, it conservatively flags 28 and 23 of 96 tracks for S1, 17 and 15 for S2, and 17 and 13 for SCR. Across all six cases, 37 distinct tracks are flagged. These possible collisions are different from the six measured E intersections. Freeze common clear tracks for any future controlled comparisons.

## RF handoff for Claude

No additional GPU time is authorized by this document. After E2 releases the GPU and Emir approves, run RF-0 and RF-1 only with a shared 480 s cap including setup, retries and failures. Keep a separate folder and ledger. Use subprocesses to isolate possible CUDA or Dr.Jit aborts. Check E and G first, then compact S2 and segmented S1. Time a trace before promising the full matrix. Record every missing case as untested.

1. RF-0 checks construction, object placement, finite channel output and path counts in isolation and one development room. Include diffraction on and off. Save actual diffracted-path counts separately from body touches. A single build failure needs a reproducible record.
2. RF-1 uses the [review's frozen isolated setup](../CLAUDE_REVIEW.md) with matched empty scenes where all human geometry is removed, including any parked box. Use the new cache helper and include the external solver, scene and driver identities. Confirm the empty object list for each comparison. Use identical tracks for rigid comparisons.
3. Keep the on-axis 5–25 dB shadow and nonzero path requirements. Record the previously rejected tissue box F* as a diagnostic. A reflected path in one room cannot override a failed isolated gate. G failed the 1M and 2M comparisons against 4M. A single 4M seed does not establish convergence at 4M.
4. Stop for review. No RF-2 or RF-3, data regeneration, training, installation, physical recordings or sealed evaluation. Passing isolated tests would still leave in-room numerical stability, cost, real-world fidelity and transfer to unseen rooms open.

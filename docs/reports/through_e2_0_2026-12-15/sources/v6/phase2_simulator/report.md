# v6 Phase 2 — corrected radio geometry (13 Dec 2026)

**Simulator version:** radio geometry `v6-centreline-2`.
`v6-centreline-1` is invalid: its walls were displaced (see `../phase1_geometry_audit/INVALID_v6-centreline-1.txt`).

**Implementation:** `simulation/robot_testing/v6_geometry_audit.py` — `centreline_walls`, `write_segments_obj`,
`check_loaded_walls`, `Scene6`.

**Tests:** `simulation/robot_testing/v6_geometry_tests.py`. Run it plain for the geometry tests (`tests.json`) and
with `post_load` for the loaded-scene tests (`post_load_tests.json`). Figures are in `figures/geometry_dev_*.png`
(current boxes on the left, corrected surfaces on the right, with each link's Tx, person and Rx).

Nothing in the installed system, the mission generator or the existing caches was changed. `Scene6` is a separate
class used only by the v6 diagnostics.

## 2.1 Corrected radio walls
1. **Same raster.** Start from the same 0.1 m wall raster that `scene_boxes` uses, so the walls are the same
   walls.
2. **Thin to centre lines.** Thin it to its centre line (`skimage.morphology.skeletonize`). Convert the 8-connected
   skeleton into chains between junctions and end points, with no triangles at diagonal steps.
3. **Simplify without gaps.** Simplify each chain with Douglas–Peucker at 5 cm tolerance. Its end points are kept,
   so neighbouring chains stay joined at bends and junctions (watertight).
4. **Restore wall ends.** Extend free chain ends along the chain direction to the raster's edge, so wall ends and
   door jambs keep their original extent. This had a half-cell overshoot from round-half-even; it was found and
   fixed before any render.
5. **Build the mesh.** Make each segment a vertical quad from 0 to 2.8 m. All segments go in one mesh per slab
   thickness, in world coordinates, added **without** `position` (see the fix above).
6. **Slab thickness.** Default 0.1 m, the same as the current material, so only the geometry changes. The local
   raster thickness from the distance transform is stored and available as an option, but it was not used in any
   reported result.
7. **Unchanged:** the LiDAR rasters, `plan_grid` (navigation), `scene_boxes` (collision and furniture), missions,
   ground truth and visibility classification. Test T4 checks this.

## 2.2 Other volumetric objects
| Object | Current | Double counting? | Assessment |
|---|---|---|---|
| Walls | closed boxes, slab 0.1 m | **yes**, 2.49 interactions per wall | replaced by centre-line surfaces |
| Furniture | closed wood boxes 0.8 m high, slab 0.05 m | yes (two thin wood slabs, ≈ 0.5–1 dB) | kept. Real furniture is partly hollow or solid; impact small; documented approximation |
| Robot | closed metal box | no (metal reflects; nothing goes through) | kept |
| Floor | closed concrete box | no (only the top face matters) | kept |
| **Person** | closed **wood** box, slab 0.08 m | yes, and the material is wrong | **the bigger problem; see below** |

**Isolated body test** (`body.json`): Tx and Rx 6 m apart, person 0.45 × 0.24 × 1.72 m at the midpoint, no
other objects.
* **Current wood box: casts no shadow.** Received power changes by +2.6 dB on the axis (the transparent box adds
  internal paths) and −0.8 dB 0.3 m off the axis. The person barely perturbs paths that pass through them.
* **Tissue box (muscle, ε = 52.7, σ = 1.74 S/m): completely opaque, with a total null behind it.** Zero paths
  within ±0.1 m of the axis, even with Sionna's first-order edge diffraction. Front-edge diffracted rays have to
  cross the box to reach the Rx, and second-order diffraction (creeping waves) isn't modelled.
* **Two crossing tissue plates with the same footprint, plus edge diffraction: a finite, smooth shadow.** 8.8 dB on
  the axis, 8.6 dB at 0.1 m, 7.2 dB at 0.3 m, recovered (−0.7 dB) at 0.6 m.
* **Literature check (not a validation).** An IEEE 802.15 contribution reports a median of about 17 dB body loss
  at 2.4 GHz, but for an antenna *next to* the body in an anechoic chamber
  ([15-08-0434](https://mentor.ieee.org/802.15/dcn/08/15-08-0434-00-0006-path-loss-due-to-human-body.pdf)).
  That is a different geometry from a person in the middle of a 6 m link. I found no verified mid-link number in
  this pass. So the plates are **less wrong** than either box, not validated. They may under-estimate on-axis
  shadowing.

Candidates tested in Phase 3, each one change on top of the corrected walls at depth 10:
* **F** muscle box, no diffraction;
* **G0** wood box + edge diffraction, to isolate diffraction;
* **G** muscle cross-plates + edge diffraction.

Edge diffraction is a global solver setting. It also acts on wall ends and door jambs, which is physical, not a
person-only change.

## 2.3 Regression tests (all 24 development rooms; sealed rooms not touched)
| Test | Result |
|---|---|
| T1 no leakage between free regions the raster separates (47 regions ≥ 0.5 m²) | **pass**, 0 merges |
| T2 random segments (7,200): surface interactions per physical wall | boxes 2.49 → centre-line **0.91** |
| T2 a wall that really separates two regions is never missed | **pass**, 0 |
| T2 spurious hits where the raster has no wall | 4 of 7,200 segments (≤ 5 cm at simplified bends) |
| T2 segments touching the raster without crossing a centre line | 242 of 7,200: glancing contacts with a wall face or a corner fragment |
| T4 LiDAR / navigation / collision rasters unchanged | **pass** |
| T6 no duplicate (collinear overlapping) surfaces | **pass**, 0 |
| T7 no surface outside the wall raster (no wall across a door) | **pass**, ≤ 0.006 m² per room |
| Post-load: loaded wall bounding box equals the intended one (`check_loaded_walls`, every scene) | **pass**, 12/12 links |
| Post-load PL1: nothing above the 2.8 m walls (ray casts at z = 2.9 m) | **pass** |
| Post-load PL4: no wall where the raster has none (link segments) | **pass** |
| Post-load PL3: one hit per physical wall on link segments | 32/36. The 4 misses (links 0, 2, 7, 8) are glancing contacts: the line clips a wall face or the outer half of a thick L-corner and never reaches the centre line. Inherent to the single-surface model |
| Post-load PL2: loaded boxes match the raster count | 34/36; 2 differ by 1–2 grazing face hits on long lines |

Training-label leakage: the radio backend reads only the wall raster and writes a Sionna scene. Labels, ground
truth, missions and visibility are untouched (T4).

## 2.4 Cost
At 200k rays the corrected geometry is **cheaper**. Median per link, for a 10 s occupied + 10 s partner + empty
render:
* current boxes at depth 5: 12.4 s;
* centre-line at depth 5: 6.4 s;
* centre-line at depth 10: 7.7 s;
* G (tissue plates + diffraction, plus seed renders): 26.7 s, about 2.2× the current baseline.

## 2.5 Remaining approximations
* no ray deflection;
* glancing corner and face contacts;
* S3DIS rasters that draw both wall faces;
* furniture still as boxes;
* no ceiling;
* first-order diffraction only;
* the body is rigid plates moving by translation (breathing is lateral motion, not chest expansion);
* material properties are ITU / literature values, never measured in these buildings.

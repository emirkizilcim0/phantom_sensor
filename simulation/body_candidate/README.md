# Human radio geometry candidates

15 December 2026 · Independent simulator experiment · No production imports

[V2 preview, validation and Claude handoff](../../docs/reports/body_candidates_2026-12-15/v2/README.md) · [Original review](../../docs/reports/body_candidates_2026-12-15/CLAUDE_REVIEW.md)

The current E2 pilot uses configuration E. These files do not change its renderer, solver settings, data, or training. The candidate geometry is generated from dimensions in [phantom.py](phantom.py). It contains no inference logic. Units are metres. The origin is between the feet on the floor, Z points up, and at zero yaw the chest faces +Y. Choose one heading before each mission, independently of the radio link.

## Reproduction

From the repository root in the Python 3.11 environment with NumPy and Mitsuba, run the following commands. Matplotlib is only needed to export the drawing. The output directory must be new.

```powershell
python -B -m simulation.body_candidate.cpu_check
python -B -m simulation.body_candidate.preview body_preview_local
python -B -m simulation.body_candidate.clearance_audit --verify
```

The merged OBJ uses the common ground frame. Each per-part OBJ is centred on its bounding box. The associated JSON gives its centre in the ground frame. The adapter uses only the separate meshes. Loading both sets together would duplicate surfaces.

## Rationale and approximations

- **Single surface.** A connected 10-triangle standing silhouette with one 0.24 m material slab. The screen is an orientation-sensitive diagnostic for single crossings. It can virtually disappear edge-on. Its outline and uniform slab are deliberate simplifications.
- **Compact.** One sealed, rigid loft with 20 vertices, 36 triangles and 54 unique mesh edges. It has no internal joints. Its simplified outline also changes the reflecting surfaces, so comparing it with the segmented body cannot isolate the effect of edge count.
- **Segmented.** Six-sided sections form 16 closed parts. [Januszkiewicz, section 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC6211019/) studied simplified prisms with different geometry and materials. V2 uses the project's G settings for every candidate, with relative permittivity 52.7 and conductivity 1.74 S/m. This homogeneous proxy omits skin, clothing and other layers. Each shape starts 2 mm above the floor.
- **Transmission.** Each closed part uses half its maximum front-to-back depth as the slab thickness per face. This is a high-loss approximation for a central broadside crossing. The segmented joints overlap intentionally. Internal end caps and extra crossings may introduce artificial reflections or attenuation. The compact loft avoids those surfaces.
- **Breathing.** In the segmented body the thorax and abdomen translate together at 0.25 Hz with default peak-to-peak excursions of 4 and 5 mm. [De Groote et al.](https://pubmed.ncbi.nlm.nih.gov/9375316/) measured chest motion in seated subjects. Standing motion, abdominal displacement and the seeded variations in Breath.for_mission are assumptions. There is no skin expansion. Arms and legs keep a fixed pose. Remove any breathing component from supplied sway before adding regional motion.
- **Propagation.** All three shapes await RF convergence and comparison with real recordings. Never select one by localization accuracy or use it as a mathematical inference teacher.

## Adapter

[scene_adapter.py](scene_adapter.py) accepts a **fresh, disposable** Scene6 configured with corrected walls, a single original box, no diffuse scattering, and at most 10 packets per segment. Installation replaces the box through one scene edit. A separate empty instance removes it entirely. Never reuse these instances for E or G. Call the adapter's observe method instead of the base scene's observe method.

```python
# For a future separately budgeted diagnostic, after creating fresh_scene6.
from simulation.body_candidate.scene_adapter import DiagnosticBody
from simulation.body_candidate.phantom import Breath
import numpy as np

body = DiagnosticBody(fresh_scene6, new_mesh_folder, "segmented", yaw_deg=90)
# Hold this array and phase fixed across all three sequential stops.
shift = np.zeros((mission_packet_count + 1, 2))
breath = Breath(excursion_m=.004, hz=.25, phase_rad=0.)
for stop, start, end in windows:
    fresh_scene6.move_receiver(stops[stop])
    cfr, paths, touches = body.observe(person_xy, shift, ray_seed, start, end-start, breath)
    # Persist outputs only under a new diagnostic cache identity.
```

For a rigid-motion comparison use the exact same displacement track with `breath=None` for each shape. For empties use `kind="empty"`, a zero shift and `breath=None`. Use object removal for all controls too. The historical E and G paths can leave parked geometry, so check the live object list in the diagnostic driver.

Pass the entire trajectory to observe. Before tracing, the adapter checks swept 3D part bounds against both the original wall raster boxes and simplified wall segments, plus 0.8 m furniture. The bound can reject a physically clear trajectory. The separate clearance audit needs the project's development plans and maps, SciPy and scikit-image. The optional second check uses Shapely 2.

There is no cache writer here. For new diagnostics call scene_adapter.cache_key with the exported spec, anchor, track, breath, scene digest, complete solver settings and version, Tx/Rx, seed, packet start and count. Include external driver and scene-builder hashes in the scene digest. This helper hashes the two candidate modules, material, yaw and mesh identities. No program here automatically runs a radio simulation.

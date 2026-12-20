"""Search regions cut from the T26 heatmap on the dashboard's 24 x 24 grid (0.6 m cells). Drawing only.

`regions(heat, budget)` returns two boolean 24 x 24 masks (row-major like walk_sensing.XY):
* area: the most probable cells whose total area stays within `budget` m^2 (the F5 funnel's area);
* core: the smallest set of most probable cells that holds half of the heatmap's probability.
Checked against the funnel on saved T26 test walks: simulation/v6next/heat_contour_check.py.
"""
import numpy as np

CELL_AREA = 0.36


def regions(heat, budget, core_mass=0.5):
    h = np.asarray(heat, float).ravel()
    order = np.argsort(-h, kind="stable")
    n_area = int(np.floor(budget / CELL_AREA + 1e-9))
    area = np.zeros(h.size, bool)
    area[order[:n_area]] = True
    total = h.sum()
    k = int(np.searchsorted(np.cumsum(h[order]), core_mass * total)) + 1 if total > 0 else 0
    core = np.zeros(h.size, bool)
    core[order[:k]] = True
    return area, core & area


def funnel_area(f):
    return np.deg2rad(f["width_deg"]) / 2 * (f["far"] ** 2 - f["near"] ** 2)

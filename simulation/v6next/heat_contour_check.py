"""Heatmap contours vs the F5 funnel on saved T26 predictions. CPU only, no training.

    python -B simulation/v6next/heat_contour_check.py

Rule: docs/reports/heatmap_display_2026-12-20/RULE.md. Writes results.json there.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.funnel import contains  # noqa: E402

SRC = ROOT / "slam_out" / "v6_next" / "transfer_26"
OUT = ROOT / "docs" / "reports" / "heatmap_display_2026-12-20"
R, A, DR = 14, 72, 0.5
RING = np.arange(R)
CELL = (np.pi / A) * DR * DR * (2 * RING + 1)          # area of one polar cell in ring i (m^2)


def sector_area(f):
    return np.deg2rad(f[:, 1]) / 2 * (f[:, 3] ** 2 - f[:, 2] ** 2)


def cell_of(y):
    r = np.linalg.norm(y, axis=1)
    a = np.degrees(np.arctan2(y[:, 1], y[:, 0])) % 360
    i = np.floor(r / DR).astype(int)
    j = np.floor(a / (360 / A)).astype(int) % A
    return i, j, r < R * DR


def region_by_area(p, budget):
    """Most probable cells per m^2, whole cells, total area <= budget."""
    dens = (p / CELL[:, None]).ravel()
    order = np.argsort(-dens, kind="stable")
    area = np.repeat(CELL, A)[order]
    keep = order[np.cumsum(area) <= budget + 1e-9]
    mask = np.zeros(R * A, bool)
    mask[keep] = True
    return mask.reshape(R, A)


def region_by_mass(p, level):
    """Smallest set of densest cells holding at least `level` of the probability."""
    dens = (p / CELL[:, None]).ravel()
    order = np.argsort(-dens, kind="stable")
    k = int(np.searchsorted(np.cumsum(p.ravel()[order]), level)) + 1
    mask = np.zeros(R * A, bool)
    mask[order[:k]] = True
    return mask.reshape(R, A)


def blobs(mask):
    """Connected pieces on the polar grid (angle wraps)."""
    seen, n = np.zeros_like(mask), 0
    for s in zip(*np.nonzero(mask)):
        if seen[s]:
            continue
        n += 1
        stack = [s]
        seen[s] = True
        while stack:
            i, j = stack.pop()
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, b = i + di, (j + dj) % A
                if 0 <= a < R and mask[a, b] and not seen[a, b]:
                    seen[a, b] = True
                    stack.append((a, b))
    return n


def boot(diff, draws=5000, seed=2600):
    n = len(diff) // 8
    rng = np.random.default_rng(seed)
    ix = (rng.integers(n, size=(draws, n, 1)) * 8 + np.arange(8)).reshape(draws, -1)
    d = diff[ix].mean(1)
    return float(diff.mean()), float(np.quantile(d, .025)), float(np.quantile(d, .975))


def analyse(part):
    z = np.load(SRC / f"{part}_predictions.npz")
    y, p, single = z["target"], z["posterior"], z["single"]
    budget = sector_area(single)
    funnel = np.array([contains(dict(zip(("direction", "width_deg", "near", "far"), f)), np.zeros(2), t)
                       for f, t in zip(single, y)])
    i, j, inside = cell_of(y)
    hot, used, pieces = [], [], []
    for k in range(len(y)):
        m = region_by_area(p[k], budget[k])
        hot.append(bool(inside[k] and m[min(i[k], R - 1), j[k]]))
        used.append(float((m * CELL[:, None]).sum()))
        pieces.append(blobs(m))
    hot = np.array(hot)
    out = dict(walks=len(y), buildings=len(y) // 8,
               funnel=int(funnel.sum()), hot_cells=int(hot.sum()),
               funnel_rate=float(funnel.mean()), hot_rate=float(hot.mean()),
               difference=boot(hot.astype(float) - funnel.astype(float)),
               rescued=int((hot & ~funnel).sum()), lost=int((~hot & funnel).sum()),
               mean_funnel_area=float(budget.mean()), mean_hot_area=float(np.mean(used)),
               hot_two_or_more_blobs=float(np.mean(np.array(pieces) > 1)),
               walker_beyond_heatmap=int((~inside).sum()))
    for level in (0.5, 0.8):
        masks = [region_by_mass(p[k], level) for k in range(len(y))]
        got = np.array([bool(inside[k] and masks[k][min(i[k], R - 1), j[k]]) for k in range(len(y))])
        out[f"mass_{int(level * 100)}"] = dict(contains=float(got.mean()),
                                               mean_area=float(np.mean([(m * CELL[:, None]).sum() for m in masks])))
    return out


def analyse_display(part):
    """The same comparison on the dashboard's 24 x 24 grid, with the exact function the simulator draws."""
    from models.dual_funnel import display_heat
    from models.heat_contours import regions
    from models.walk_sensing import XY
    z = np.load(SRC / f"{part}_predictions.npz")
    y, p, single = z["target"], z["posterior"], z["single"]
    budget = sector_area(single)
    funnel = np.array([contains(dict(zip(("direction", "width_deg", "near", "far"), f)), np.zeros(2), t)
                       for f, t in zip(single, y)])
    xy = XY.astype(float)
    # The 0.6 m square(s) holding the walker. XY is float32, and some matched endpoints lie exactly on a
    # cell edge, so a walker on an edge belongs to both neighbouring squares (the region is a closed set).
    near = np.abs(y[:, None, :] - xy[None]).max(2) <= 0.3 + 1e-5
    on_grid = near.any(1)
    area_hit, core_hit, core_area = [], [], []
    for k in range(len(y)):
        a, c = regions(display_heat(p[k]), budget[k])
        area_hit.append(bool((a & near[k]).any()))
        core_hit.append(bool((c & near[k]).any()))
        core_area.append(c.sum() * 0.36)
    area_hit = np.array(area_hit)
    return dict(area=int(area_hit.sum()), area_rate=float(area_hit.mean()),
                difference=boot(area_hit.astype(float) - funnel.astype(float)),
                core_rate=float(np.mean(core_hit)), core_mean_area=float(np.mean(core_area)),
                walker_off_grid=int((~on_grid).sum()))


def main():
    res = {part: analyse(part) for part in ("test", "matched")}
    res["display_grid"] = {part: analyse_display(part) for part in ("test", "matched")}
    o, m = res["test"]["difference"], res["matched"]["difference"]
    res["adopt"] = bool(o[0] > 0 and o[1] > 0 and m[0] >= 0)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

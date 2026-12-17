"""V6-next Phase B, diagnostic B1 (CPU): physical-optics (PO) reference vs ray-optical (GO, Sionna-style specular)
response of candidate body shapes, in free space, at 2.462 GHz.

Why: D1 showed that the rendered body-E response varies ~11 dB across the three stops while the bistatic path loss
varies ~2.4 dB, with zero within-mission correlation. Sionna's image method reflects only on flat primitives using
the face normal (verified in sionna/rt/path_solvers/image_method.py), so any faceted body is a set of small mirrors.
This script quantifies, for the same shapes, the smooth PO response (the standard high-frequency surface-integral
reference; includes the finite-facet lobe broadening that GO lacks) against the GO glint response.

Bodies (vertical axis z, base at z = 0):
  box_wood    0.40 x 0.20 x 1.70 m, ITU wood (body E's shape and material)
  box_muscle  same box, muscle (Gabriel 1996 at 2.45 GHz: eps_r 52.7, sigma 1.74 S/m)
  ellcyl      elliptic cylinder, semi-axes 0.18 x 0.11 m, height 1.70 m, muscle (smooth surface; PO only)
  ellcyl_N    the same cylinder as an N-facet prism (N = 16, 64) for GO (what a Sionna mesh would be)
PO: scalar Kirchhoff (Helmholtz) integral with tangent-plane surface fields (1+R)U_i and (1-R)dU_i/dn, local Fresnel
(TE, vertical E) coefficient of the body material, spherical-wave incidence and observation, lit facets only
(n . k_i < 0), patches <= lambda/8. The kernel (1+R)(n.k_s) + (1-R)(n.k_i) contains the reflected part AND the
black-body part that forms the forward-scattered shadow (first version omitted the latter; corrected 15 Dec).
GO: image-source specular reflection from each planar facet, valid only if the specular point lies on the facet.
Breathing: the body is displaced 4 mm along its facing normal; the dynamic response is |U(4 mm) - U(0)|.

Limitations: PO neglects creeping waves, edge diffraction and multiple interactions; single frequency; free space
(no walls). It is used as a reference for the BEHAVIOUR (smoothness, level, distance dependence), not as ground truth.

    python simulation/v6next/body_po.py   -> slam_out/v6_next/02_body_research/B1_po_vs_go.json (+ .npz)
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "slam_out/v6_next/02_body_research"
C0, FC = 299_792_458.0, 2.462e9
K = 2 * np.pi * FC / C0
LAM = C0 / FC
EPS0 = 8.854e-12
MUSCLE = 52.7 - 1j * 1.74 / (2 * np.pi * FC * EPS0)
WOOD = 1.99 - 1j * (0.0047 * (FC / 1e9) ** 1.0718) / (2 * np.pi * FC * EPS0)   # ITU-R P.2040 wood


def fresnel_te(cos_i, eps):
    s2 = 1 - cos_i ** 2
    root = np.sqrt(eps - s2 + 0j)
    return (cos_i - root) / (cos_i + root)


def box_patches(a, b, h, dl):
    """Outward-normal patches of an a (x) by b (y) by h box centred on the z axis: centres [N,3], normals, areas."""
    P, N, A = [], [], []
    for (n, u0, u1, ax_u, fixed) in ((np.array([0, 1, 0.]), -a / 2, a / 2, 0, (1, b / 2)), (np.array([0, -1, 0.]), -a / 2, a / 2, 0, (1, -b / 2)),
                                     (np.array([1, 0, 0.]), -b / 2, b / 2, 1, (0, a / 2)), (np.array([-1, 0, 0.]), -b / 2, b / 2, 1, (0, -a / 2))):
        nu, nz = max(2, int(np.ceil((u1 - u0) / dl))), max(2, int(np.ceil(h / dl)))
        u = u0 + (np.arange(nu) + .5) * (u1 - u0) / nu
        z = (np.arange(nz) + .5) * h / nz
        U, Z = np.meshgrid(u, z)
        c = np.zeros((U.size, 3))
        c[:, ax_u], c[:, fixed[0]], c[:, 2] = U.ravel(), fixed[1], Z.ravel()
        P.append(c), N.append(np.tile(n, (U.size, 1))), A.append(np.full(U.size, (u1 - u0) / nu * h / nz))
    return np.concatenate(P), np.concatenate(N), np.concatenate(A)


def ellcyl_patches(ax, ay, h, dl):
    """Smooth elliptic cylinder: exact outward normals at each patch."""
    per = np.pi * (3 * (ax + ay) - np.sqrt((3 * ax + ay) * (ax + 3 * ay)))
    nt, nz = int(np.ceil(per / dl)), int(np.ceil(h / dl))
    t = (np.arange(nt) + .5) * 2 * np.pi / nt
    z = (np.arange(nz) + .5) * h / nz
    x, y = ax * np.cos(t), ay * np.sin(t)
    n = np.stack([np.cos(t) / ax, np.sin(t) / ay], 1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    ds = np.hypot(-ax * np.sin(t), ay * np.cos(t)) * 2 * np.pi / nt
    T, Zg = np.meshgrid(np.arange(nt), z)
    P = np.stack([x[T.ravel()], y[T.ravel()], Zg.ravel()], 1)
    N = np.concatenate([n[T.ravel()], np.zeros((T.size, 1))], 1)
    return P, N, (ds[T.ravel()] * h / nz)


def prism_facets(ax, ay, h, nf):
    """N-facet prism inscribed in the ellipse: list of (p0, p1) bottom edge endpoints (x, y) and outward normals."""
    t = np.arange(nf + 1) * 2 * np.pi / nf
    v = np.stack([ax * np.cos(t), ay * np.sin(t)], 1)
    out = []
    for i in range(nf):
        p0, p1 = v[i], v[i + 1]
        d = p1 - p0
        n = np.array([d[1], -d[0]]) / np.linalg.norm(d)
        if n @ ((p0 + p1) / 2) < 0:
            n = -n
        out.append((p0, p1, n))
    return out, h


def box_facets(a, b):
    c = [(-a / 2, -b / 2), (a / 2, -b / 2), (a / 2, b / 2), (-a / 2, b / 2), (-a / 2, -b / 2)]
    out = []
    for i in range(4):
        p0, p1 = np.array(c[i]), np.array(c[i + 1])
        d = p1 - p0
        n = np.array([d[1], -d[0]]) / np.linalg.norm(d)
        if n @ ((p0 + p1) / 2) < 0:
            n = -n
        out.append((p0, p1, n))
    return out


def rot(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


def po_field(P, N, A, eps, tx, rx, shift, yaw):
    """PO scattered field at rx for unit spherical source e^{-jkr}/r at tx. Body rotated by yaw, then shifted."""
    R = rot(yaw)
    P = P @ R.T + shift
    N = N @ R.T
    v1 = P - tx
    r1 = np.linalg.norm(v1, axis=1)
    ki = v1 / r1[:, None]
    v2 = rx - P
    r2 = np.linalg.norm(v2, axis=1)
    ks = v2 / r2[:, None]
    cos_i = -(N * ki).sum(1)
    lit = cos_i > 0
    Rf = fresnel_te(np.clip(cos_i, 0, 1), eps)
    kappa = (1 + Rf) * (N * ks).sum(1) + (1 - Rf) * (N * ki).sum(1)
    integrand = 1j * K / (4 * np.pi) * kappa * np.exp(-1j * K * (r1 + r2)) / (r1 * r2) * A
    return np.sum(integrand[lit])


def go_field(facets, h, eps, tx, rx, shift, yaw):
    """Specular image-source contributions from vertical planar facets (Sionna image method behaviour)."""
    R2 = rot(yaw)[:2, :2]
    U, hits = 0j, 0
    for p0, p1, n in facets:
        q0, q1, nn = R2 @ p0 + shift[:2], R2 @ p1 + shift[:2], R2 @ n
        if nn @ (tx[:2] - q0) <= 0 or nn @ (rx[:2] - q0) <= 0:
            continue
        # image of tx in the facet plane (vertical plane through q0 with normal nn)
        d = (tx[:2] - q0) @ nn
        img = np.r_[tx[:2] - 2 * d * nn, tx[2]]
        # intersection of image->rx with the plane
        dir_ = rx - img
        den = dir_[:2] @ nn
        if abs(den) < 1e-12:
            continue
        s = ((q0 - img[:2]) @ nn) / den
        if not 0 < s < 1:
            continue
        hp = img + s * dir_
        e = q1 - q0
        u = (hp[:2] - q0) @ e / (e @ e)
        if not (0 <= u <= 1 and shift[2] <= hp[2] <= shift[2] + h):
            continue
        L = np.linalg.norm(rx - img)
        cos_i = abs(((hp - tx) / np.linalg.norm(hp - tx))[:2] @ nn)
        U += fresnel_te(cos_i, eps) * np.exp(-1j * K * L) / L
        hits += 1
    return U, hits


def stats(U, dU, d1, d2):
    a = np.abs(U)
    pos = a > 0
    out = dict(zero_fraction=float((~pos).mean()))
    if pos.sum() > 3:
        db = 20 * np.log10(a[pos])
        out.update(range_p90_p10_dB=float(np.quantile(db, .9) - np.quantile(db, .1)))
        dyn = np.abs(dU)
        ok = dyn > 0
        r = lambda x: np.argsort(np.argsort(x))
        if ok.sum() > 3:
            out["spearman_dynamic_vs_inv_d1d2"] = float(np.corrcoef(r(dyn[ok]), r(1 / (d1 * d2)[ok]))[0, 1])
            out["dynamic_range_p90_p10_dB"] = float(np.quantile(20 * np.log10(dyn[ok]), .9) - np.quantile(20 * np.log10(dyn[ok]), .1))
        out["bistatic_rcs_dBsm_median"] = float(np.median(10 * np.log10(4 * np.pi * (d1[pos] * d2[pos]) ** 2 * a[pos] ** 2)))
    return out


def main():
    dl = LAM / 8
    bodies_po = dict(box_wood=(box_patches(0.40, 0.20, 1.70, dl), WOOD), box_muscle=(box_patches(0.40, 0.20, 1.70, dl), MUSCLE),
                     ellcyl=(ellcyl_patches(0.18, 0.11, 1.70, dl), MUSCLE))
    bodies_go = dict(box_wood=(box_facets(0.40, 0.20), 1.70, WOOD), box_muscle=(box_facets(0.40, 0.20), 1.70, MUSCLE),
                     ellcyl_16=(*prism_facets(0.18, 0.11, 1.70, 16), MUSCLE), ellcyl_64=(*prism_facets(0.18, 0.11, 1.70, 64), MUSCLE))
    tx = np.array([2.5, 2.0, 1.0])
    res = dict(frequency_hz=FC, wavelength_m=LAM, patch_m=dl, tx=tx.tolist(), scenarios={})
    arrays = {}
    # scenario A: receiver moves along a straight route 3 m away (6 m, 0.05 m steps), body facing the route
    xs = np.arange(-3.0, 3.0001, 0.05)
    route = np.stack([xs, np.full_like(xs, 3.0), np.full_like(xs, 0.3)], 1)
    # scenario B: fixed receiver, body yaw sweep 0..180 deg (1 deg) -- orientation sensitivity
    yaws = np.deg2rad(np.arange(0, 181, 1.0))
    rx_fixed = np.array([-1.0, 3.0, 0.3])
    breath = np.array([0, 0.004, 0.0])
    for name in list(bodies_po) + [b for b in bodies_go if b not in bodies_po]:
        rec = {}
        for scen in ("route", "yaw"):
            if scen == "route":
                pts, yv = route, np.zeros(len(route))
            else:
                pts, yv = np.tile(rx_fixed, (len(yaws), 1)), yaws
            d1 = np.full(len(pts), np.linalg.norm(tx - np.array([0, 0, 0.85])))
            d2 = np.linalg.norm(pts - np.array([0, 0, 0.85]), axis=1)
            for method in ("po", "go"):
                if method == "po" and name not in bodies_po:
                    continue
                if method == "go" and name not in bodies_go:
                    continue
                U, dU, H = [], [], []
                for p, y in zip(pts, yv):
                    bshift = rot(y) @ breath
                    if method == "po":
                        (P, N, A), eps = bodies_po[name]
                        u0 = po_field(P, N, A, eps, tx, p, np.zeros(3), y)
                        u1 = po_field(P, N, A, eps, tx, p, bshift, y)
                        hits = 0
                    else:
                        f, h, eps = bodies_go[name]
                        u0, hits = go_field(f, h, eps, tx, p, np.zeros(3), y)
                        u1, _ = go_field(f, h, eps, tx, p, bshift, y)
                    U.append(u0), dU.append(u1 - u0), H.append(hits)
                U, dU = np.array(U), np.array(dU)
                rec[f"{scen}_{method}"] = stats(U, dU, d1, d2)
                arrays[f"{name}/{scen}_{method}/U"] = U
                arrays[f"{name}/{scen}_{method}/dU"] = dU
        res["scenarios"][name] = rec
        print(name, json.dumps(rec), flush=True)
    res["route_x"] = xs.tolist()
    res["yaw_deg"] = np.rad2deg(yaws).tolist()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "B1_po_vs_go.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(OUT / "B1_po_vs_go.npz", **arrays)


if __name__ == "__main__":
    main()

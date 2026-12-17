"""V6-next body candidate H4-PO (CPU implementation, validated here in free space).

Hybrid "ray-traced multipath illumination + physical-optics (PO) tissue body":
  total CFR(f, t) = CFR_empty(f) + sum_ij a_i(f) b_j(f) S_ij(pose(t))
where
  a_i  = Sionna path coefficients Tx -> body reference point r0 (empty scene, no body), arrival direction k_i,
  b_j  = Sionna path coefficients Rx -> r0 (reciprocity: the Rx used as a source), arrival direction e_j; the wave
         scattered toward the Rx along path j leaves the body in direction k_s,j = -e_j,
  S_ij = (j k / lambda) * sum_lit patches kappa A exp(-j k [phi_i(r') - psi_j(r')]),
         kappa = (1 + R)(n . k_s,j) + (1 - R)(n . k_i)   (scalar Kirchhoff kernel, local tissue Fresnel R_TE;
         includes the black-body term, so the forward-scattered shadow is reproduced), lit = n . k_i < 0,
         phi_i(r) = k_i . d + (|d|^2 - (k_i . d)^2) / (2 L_i),  d = r - r0, L_i = unfolded length of path i
         (second-order / Fresnel phase about the path's image source: a 1.7 m body at 2-5 m is NOT in the far field,
         2 D^2 / lambda ~ 47 m), and psi_j likewise for the outgoing path toward the Rx (k_s,j, L_j).
Rigid translation delta of the body (breathing chest motion, sway) multiplies S_ij by exp(-j k (k_i - k_s,j) . delta)
exactly, so a 10 s, 100 Hz window costs one S evaluation per orientation, not one ray trace per 0.1 s segment.
S is evaluated at the carrier (phase error over the body across the 16 MHz band <= 0.07 rad); path delays carry the
frequency dependence. Normalization: Sionna/Friis coefficients a = lambda/(4 pi r) e^{-jkr} for isotropic antennas.

Physics included: multipath illumination from every direction the ray tracer finds, tissue Fresnel reflection,
PO lobe widths of a curved body (no glints), forward scattering / shadowing. Not included (stated limitations):
body -> environment -> body multiple interactions, creeping waves, polarization (scalar co-pol), mutual shadowing
between body parts (each part uses its own lit test), near-field coupling closer than ~1 m.

    python simulation/v6next/body_hybrid_po.py     -> slam_out/v6_next/03_body_validation/B2_hybrid_po_validation.json
"""
import json
from pathlib import Path

import numpy as np

import body_po as BP

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "slam_out/v6_next/03_body_validation"
C0, FC = BP.C0, BP.FC
K, LAM = BP.K, BP.LAM


def sphere_patches(c, r, dl):
    n_t = max(8, int(np.ceil(np.pi * r / dl)))
    P, N, A = [], [], []
    for i in range(n_t):
        th0, th1 = np.pi * i / n_t, np.pi * (i + 1) / n_t
        th = (th0 + th1) / 2
        n_p = max(6, int(np.ceil(2 * np.pi * r * np.sin(th) / dl)))
        ph = (np.arange(n_p) + .5) * 2 * np.pi / n_p
        nn = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.full(n_p, np.cos(th))], 1)
        P.append(c + r * nn), N.append(nn), A.append(np.full(n_p, r * r * (np.cos(th0) - np.cos(th1)) * 2 * np.pi / n_p))
    return np.concatenate(P), np.concatenate(N), np.concatenate(A)


def cyl_patches(cxy, ax, ay, z0, z1, dl):
    P, N, A = BP.ellcyl_patches(ax, ay, z1 - z0, dl)
    P = P + np.array([cxy[0], cxy[1], z0])
    return P, N, A


def body_model(kind="cyl", height=1.70, width=1.0, dl=None):
    """Patch sets (list of convex parts) in body coordinates: x = shoulder axis, y = facing, z up, base at z = 0.
    kind 'cyl': one elliptic cylinder (0.18 x 0.11 m semi-axes); 'parts': torso, head, two legs, two arms.
    height / width scale the body (individual differences)."""
    dl = dl or LAM / 8
    s, w = height / 1.70, width
    if kind == "cyl":
        return [cyl_patches((0, 0), 0.18 * w, 0.11 * w, 0.0, 1.70 * s, dl)]
    return [cyl_patches((0, 0), 0.17 * w, 0.10 * w, 0.85 * s, 1.50 * s, dl),
            sphere_patches(np.array([0, 0, 1.61 * s]), 0.10 * s, dl),
            cyl_patches((-0.09 * w, 0), 0.07 * w, 0.07 * w, 0.0, 0.85 * s, dl),
            cyl_patches((0.09 * w, 0), 0.07 * w, 0.07 * w, 0.0, 0.85 * s, dl),
            cyl_patches((-0.22 * w, 0), 0.04 * w, 0.04 * w, 0.80 * s, 1.45 * s, dl),
            cyl_patches((0.22 * w, 0), 0.04 * w, 0.04 * w, 0.80 * s, 1.45 * s, dl)]


def scatter_matrix(parts, k_in, k_out, r0_body, yaw, L_in, L_out, eps=BP.MUSCLE):
    """S [Ni, Nj] at the carrier. k_in [Ni,3]: propagation directions of the incident paths at the body, L_in [Ni]
    their unfolded lengths; k_out [Nj,3]: directions of the scattered waves toward the receiver, L_out [Nj].
    Body rotated by yaw about z; its base centre is placed at (r0_body.x, r0_body.y, 0)."""
    R = BP.rot(yaw)
    S = np.zeros((len(k_in), len(k_out)), complex)
    L_in, L_out = np.asarray(L_in, float), np.asarray(L_out, float)
    for P, N, A in parts:
        Pw = P @ R.T + np.array([r0_body[0], r0_body[1], 0.0])
        Nw = N @ R.T
        d = Pw - r0_body
        dd = (d ** 2).sum(1)
        pin = k_in @ d.T                                                        # [Ni, P]
        pout = k_out @ d.T                                                      # [Nj, P]
        phi = pin + (dd[None] - pin ** 2) / (2 * L_in[:, None])
        psi = pout - (dd[None] - pout ** 2) / (2 * L_out[:, None])
        nki = k_in @ Nw.T                                                       # n . k_i  [Ni, P]
        nks = k_out @ Nw.T                                                      # n . k_s  [Nj, P]
        lit = nki < 0
        Rf = BP.fresnel_te(np.clip(-nki, 0, 1), eps)
        X = lit * A[None] * np.exp(-1j * K * phi)                               # [Ni, P]
        Y = np.exp(1j * K * psi)                                                # [Nj, P]
        # kappa = (1+R) nks + (1-R) nki, split so that S stays a sum of matrix products
        S += ((X * (1 + Rf)) @ (Y * nks).T) + ((X * (1 - Rf) * nki) @ Y.T)
    return (1j * K / LAM) * S


def translation_phase(k_in, k_out, delta):
    """[T, Ni, Nj] exp(-j k (k_i - k_s) . delta_t) for rigid translations delta [T, 3]."""
    return np.exp(-1j * K * ((k_in @ delta.T).T[:, :, None] - (k_out @ delta.T).T[:, None, :]))


def free_space_path(src, dst):
    """Friis coefficient, propagation direction at dst, and length of the free-space path src -> dst."""
    v = dst - src
    r = np.linalg.norm(v)
    return LAM / (4 * np.pi * r) * np.exp(-1j * K * r), v / r, r


def body_term(parts, src, dst, r0, yaw=0.0, delta=None):
    """Free-space helper: body contribution for a single LoS illumination path src -> r0 and r0 -> dst."""
    a, ki, li = free_space_path(src, r0)
    b, e, lo = free_space_path(dst, r0)
    S = scatter_matrix(parts, ki[None], -e[None], r0, yaw, [li], [lo])[0, 0]
    if delta is not None:
        S = S * translation_phase(ki[None], -e[None], np.atleast_2d(delta))[:, 0, 0]
    return a * b * S


def validate():
    res = {}
    tx = np.array([2.5, 2.0, 1.0])
    r0 = np.array([0.0, 0.0, 0.85])
    cyl, parts = body_model("cyl"), body_model("parts")
    rk = lambda v: np.argsort(np.argsort(v))
    # V1: hybrid operator (single reference point + Fresnel phase) vs the exact spherical-wave PO integral (body_po)
    err = []
    for x in np.arange(-3.0, 3.0001, 0.25):
        rx = np.array([x, 3.0, 0.3])
        hyb = body_term(cyl, tx, rx, r0)
        P, N, A = cyl[0]
        sph = BP.po_field(P, N, A, BP.MUSCLE, tx, rx, np.zeros(3), 0.0) * LAM / (4 * np.pi)
        err.append(20 * np.log10(abs(hyb) / abs(sph)))
    res["V1_hybrid_vs_spherical_PO_dB"] = dict(median_abs=float(np.median(np.abs(err))), max_abs=float(np.max(np.abs(err))))
    # V2: small plate (0.1 x 0.1 m, PEC-like R = -1 via huge eps) monostatic RCS at 6 m vs analytic 4 pi A^2 / lambda^2
    dl = LAM / 16
    n_u = int(round(0.1 / dl))
    u = (np.arange(n_u) + .5) * 0.1 / n_u - 0.05
    U, Z = np.meshgrid(u, u + 1.0)
    plate = [(np.stack([U.ravel(), np.zeros(U.size), Z.ravel()], 1), np.tile([0, 1.0, 0], (U.size, 1)), np.full(U.size, (0.1 / n_u) ** 2))]
    r0p, src = np.array([0.0, 0.0, 1.0]), np.array([0.0, 6.0, 1.0])
    a, ki, li = free_space_path(src, r0p)
    S = scatter_matrix(plate, ki[None], -ki[None], np.array([0, 0, 1.0]), 0.0, [li], [li], eps=1e9 - 1e9j)[0, 0]
    sig = 4 * np.pi * (abs(S) * LAM / (4 * np.pi)) ** 2
    res["V2_plate_monostatic_rcs_error_dB"] = float(10 * np.log10(sig / (4 * np.pi * 0.01 ** 2 / LAM ** 2)))
    # V3: shadowing: Tx and Rx on opposite sides of the body (4 m link through the body centre), Rx moved laterally
    offs = np.arange(-1.0, 1.0001, 0.05)
    for name, pp in (("cyl", cyl), ("parts", parts)):
        out = {}
        for yname, yaw in (("broadside", 0.0), ("side_on", np.pi / 2)):
            prof = []
            for o in offs:
                txs, rxs = np.array([0.0, -2.0, 1.0]), np.array([o, 2.0, 1.0])
                los = free_space_path(txs, rxs)[0]
                prof.append(float(20 * np.log10(abs(los + body_term(pp, txs, rxs, r0, yaw)) / abs(los))))
            out[yname] = dict(on_axis_dB=prof[len(offs) // 2], min_dB=min(prof), profile=prof)
        res[f"V3_shadow_{name}"] = out
    res["V3_offsets_m"] = offs.tolist()
    # V4: bistatic RCS vs bistatic angle (Tx 3 m in front, Rx on a 3 m circle)
    ang = np.deg2rad(np.arange(0, 181, 5))
    for name, pp in (("cyl", cyl), ("parts", parts)):
        rcs = []
        txv = np.array([0.0, 3.0, 1.0])
        for t in ang:
            rxv = np.array([3.0 * np.sin(t), 3.0 * np.cos(t), 1.0])
            a, ki, li = free_space_path(txv, r0)
            b, e, lo = free_space_path(rxv, r0)
            S = scatter_matrix(pp, ki[None], -e[None], r0, 0.0, [li], [lo])[0, 0]
            rcs.append(float(10 * np.log10(4 * np.pi * (abs(S) * LAM / (4 * np.pi)) ** 2 * (li * lo) ** 0)))
        res[f"V4_bistatic_rcs_dBsm_{name}"] = dict(bistatic_angle_deg=np.rad2deg(ang).tolist(), rcs=rcs, monostatic=rcs[0],
                                                     median_0_150=float(np.median(rcs[:31])))
    # V5: breathing (4 mm along facing) dynamic response along the 6 m route: smoothness and distance dependence
    for name, pp in (("cyl", cyl), ("parts", parts)):
        dyn, d12 = [], []
        for x in np.arange(-3.0, 3.0001, 0.05):
            rx = np.array([x, 3.0, 0.3])
            t = body_term(pp, tx, rx, r0, delta=np.array([[0, 0, 0], [0, 0.004, 0]]))
            dyn.append(abs(t[1] - t[0]))
            d12.append(np.linalg.norm(tx - r0) * np.linalg.norm(rx - r0))
        dyn, d12 = np.array(dyn), np.array(d12)
        step = np.abs(np.diff(20 * np.log10(dyn)))
        res[f"V5_breathing_dynamic_{name}"] = dict(spearman_vs_inv_d1d2=float(np.corrcoef(rk(dyn), rk(1 / d12))[0, 1]),
                                                    range_p90_p10_dB=float(np.quantile(20 * np.log10(dyn), .9) - np.quantile(20 * np.log10(dyn), .1)),
                                                    max_step_dB_per_5cm=float(step.max()), median_step_dB_per_5cm=float(np.median(step)))
    # V6: rigid-translation phase vs re-evaluating S at the shifted body (Fresnel term makes it approximate)
    d = np.array([0.003, 0.004, 0.0])
    rx = np.array([-1.0, 3.0, 0.3])
    t0 = body_term(cyl, tx, rx, r0, delta=d[None])[0]
    t1 = body_term([(P + d, N, A) for P, N, A in cyl], tx, rx, r0)
    res["V6_translation_phase_rel_error"] = float(abs(t1 - t0) / abs(t1))
    return res


def main():
    res = validate()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "B2_hybrid_po_validation.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        if k.startswith("V3_shadow"):
            print(k, {y: (round(w["on_axis_dB"], 1), round(w["min_dB"], 1)) for y, w in v.items()})
        elif k.startswith("V4"):
            print(k, "monostatic", round(v["monostatic"], 1), "median(0-150 deg)", round(v["median_0_150"], 1))
        elif k != "V3_offsets_m":
            print(k, v)


if __name__ == "__main__":
    main()

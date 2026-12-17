"""H4-PO CSI synthesis from extracted path rows (corrected 16 Dec 2026; reviewed copy in reviewed_2026-12-15/).

ONE convention for every term (Sionna's, verified in preflight tests A-C):
    coefficient at absolute frequency f = fc + df :   a_raw * exp(-j 2 pi f tau_abs)
  empty CFR(f)  = sum_paths(tx->rx)   a_raw exp(-j 2 pi f tau)
  body(f, t)    = sum_g sum_ij  [a_i exp(-j2pi f tau_i)] [b_j exp(-j2pi f tau_j)] S^g_ij * T_ij(t)
                  i: tx -> body reference point of group g (incoming, stored per stop), j: stop -> same point
                  (reciprocal; outgoing direction toward the receiver = -k_j); S^g: PO scattering of the body parts
                  attached to reference g (legs -> 0.45 m, torso + arms -> 1.10 m, head -> 1.60 m; the single-cylinder
                  body is cut into three height slabs); Fresnel phase uses each path's unfolded length c*tau.
  T_ij(t)       = exp(-j k (k_i - k_s,j) . delta(t))   rigid translation of the body (breathing, sway, movement);
                  separable in i and j, evaluated at 10 Hz and linearly interpolated to 100 Hz (motion < 1.5 Hz).
Paths per set are pruned to the strongest ones carrying 99.9% of the power (at most 64); pruning is recorded.
"""
import numpy as np

import body_hybrid_po as H

C0 = 299_792_458.0
FC = 2.462e9
DF = (np.arange(52) - 26) * 312.5e3
F_ABS = FC + DF
REF_Z = (0.45, 1.10, 1.60)


def body_groups(kind="parts", height=1.70, width=1.0):
    """List of (reference index, parts) in body coordinates (base at z = 0)."""
    s, w, dl = height / 1.70, width, H.LAM / 8
    if kind == "parts":
        P = H.body_model("parts", height, width)
        return [(0, [P[2], P[3]]), (1, [P[0], P[4], P[5]]), (2, [P[1]])]
    out = []
    for r, (z0, z1) in enumerate(((0.0, 0.75), (0.75, 1.40), (1.40, 1.70))):
        out.append((r, [H.cyl_patches((0, 0), 0.18 * w, 0.11 * w, z0 * s, z1 * s, dl)]))
    return out


def prune(rows, keep=0.999, nmax=64):
    if len(rows) == 0:
        return rows, 0.0
    p = rows[:, 0] ** 2 + rows[:, 1] ** 2
    o = np.argsort(-p)
    c = np.cumsum(p[o]) / p.sum()
    n = min(nmax, int(np.searchsorted(c, keep) + 1))
    return rows[o[:n]], float(c[n - 1])


def coef(rows, f=F_ABS):
    """[N, F] complex coefficients at absolute frequencies."""
    a = rows[:, 0] + 1j * rows[:, 1]
    return a[:, None] * np.exp(-2j * np.pi * f[None] * rows[:, 2][:, None])


def empty_cfr(txrx_rows):
    return coef(txrx_rows).sum(0)


def body_window(inc_sets, out_sets, ref_pts, groups, yaw, delta10):
    """[T10, 52] body term for one stop window. inc_sets/out_sets: rows per reference index; ref_pts [3, 3] world
    reference points (same xy); delta10 [T10, 3] translations at 10 Hz."""
    tot = np.zeros((len(delta10), 52), complex)
    for r, parts in groups:
        ri, _ = prune(inc_sets[r])
        ro, _ = prune(out_sets[r])
        if len(ri) == 0 or len(ro) == 0:
            continue
        ki, kj = ri[:, 3:6], -ro[:, 3:6]                                    # incident / outgoing propagation directions
        S = H.scatter_matrix(parts, ki, kj, ref_pts[r], yaw, ri[:, 2] * C0, ro[:, 2] * C0)   # [Ni, Nj]
        A = np.exp(-1j * H.K * (delta10 @ ki.T))                            # [T, Ni]
        B = np.exp(1j * H.K * (delta10 @ kj.T))                             # [T, Nj]
        Ci, Cj = coef(ri), coef(ro)                                         # [Ni, F], [Nj, F]
        M = np.einsum("ij,tj,jf->tif", S, B, Cj)                            # [T, Ni, F]
        tot += np.einsum("ti,if,tif->tf", A, Ci, M)
    return tot


def upsample(x10, n):
    """Linear interpolation of a 10 Hz complex series to n samples at 100 Hz."""
    t10 = np.arange(len(x10)) * 10.0
    t = np.arange(n)
    return np.stack([np.interp(t, t10, x10[:, k].real) + 1j * np.interp(t, t10, x10[:, k].imag) for k in range(x10.shape[1])], 1)


def window_cfr(empty, inc_sets, out_sets, ref_pts, groups, yaw, delta100):
    """[n, 52] clean CFR of one listening window (100 Hz) = empty + body."""
    n = len(delta100)
    d10 = delta100[::10]
    if len(d10) * 10 < n:
        d10 = np.vstack([d10, delta100[-1:]])
    body = upsample(body_window(inc_sets, out_sets, ref_pts, groups, yaw, d10), n)
    return (empty[None] + body).astype(np.complex64)

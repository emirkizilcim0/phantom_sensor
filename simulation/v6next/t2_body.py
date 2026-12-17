"""transfer_02 body B2 (anatomical parts, non-rigid breathing) and its frozen physical validation vs H4-PO-parts (CPU).

B2 parts (body frame: x = shoulder axis, y = facing, z up; scaled by height h / 1.75 and width w):
  head sphere r 0.095 @ 1.62 | neck cyl r 0.055, 1.45-1.54 | thorax ellcyl 0.16 x 0.11, 1.12-1.45 |
  abdomen ellcyl 0.15 x 0.10, 0.92-1.12 | pelvis ellcyl 0.17 x 0.11, 0.78-0.95 | upper arms r 0.045 @ x +-0.22, 1.12-1.45 |
  forearms r 0.04 @ +-0.25, 0.85-1.12 | thighs r 0.075 @ +-0.09, 0.45-0.82 | shanks r 0.055 @ +-0.09, 0.05-0.45.
Muscle-equivalent permittivity at 2.462 GHz (Gabriel 1996: eps_r 52.7, sigma 1.74 S/m; as H4-PO). Overlapping parts
each keep their own lit test (as H4-PO). Breathing group = thorax and abdomen patches whose normal faces forward
(n . y > 0.2): they move along the facing direction by b(t) on top of the rigid body motion.
    python simulation/v6next/t2_body.py -> slam_out/v6_next/transfer_02/BODY_VALIDATION.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
import body_hybrid_po as H  # noqa: E402
import body_po as BP  # noqa: E402

OUT = ROOT / "slam_out/v6_next/transfer_02"


def b2_parts(height=1.75, width=1.0, dl=None):
    """Returns (rigid_parts, chest_parts) lists of (P, N, A)."""
    dl = dl or H.LAM / 8
    s, w = height / 1.75, width
    cyl = lambda cx, ax, ay, z0, z1: H.cyl_patches((cx * w, 0), ax * w, ay * w, z0 * s, z1 * s, dl)
    rigid = [H.sphere_patches(np.array([0, 0, 1.62 * s]), 0.095 * s, dl), cyl(0, .055, .055, 1.45, 1.54), cyl(0, .17, .11, .78, .95)]
    for sx in (-1, 1):
        rigid += [cyl(sx * .22, .045, .045, 1.12, 1.45), cyl(sx * .25, .04, .04, .85, 1.12), cyl(sx * .09, .075, .075, .45, .82),
                  cyl(sx * .09, .055, .055, .05, .45)]
    chest, back = [], []
    for P, N, A in (cyl(0, .16, .11, 1.12, 1.45), cyl(0, .15, .10, .92, 1.12)):
        f = N[:, 1] > 0.2
        chest.append((P[f], N[f], A[f])); back.append((P[~f], N[~f], A[~f]))
    return rigid + back, chest


def h4po_parts():
    return H.body_model("parts"), []


def term(parts, src, dst, r0, yaw=0.0, delta=None):
    if not parts:
        return 0.0 if delta is None else np.zeros(len(delta), complex)
    return H.body_term(parts, src, dst, r0, yaw, delta)


def validate(body):
    rigid, chest = body
    allp = rigid + chest
    r0 = np.array([0.0, 0.0, 1.10])
    res = {}
    # G2 shadow, corrected heights (Tx 1.3, Rx 0.8), 3 m link
    sh = {}
    for d_rx in (0.5, 1.5):
        for yn, yaw in (("broadside", 0.0), ("side_on", np.pi / 2)):
            tx, rx = np.array([0, -(3 - d_rx), 1.3]), np.array([0, d_rx, 0.8])
            los = H.free_space_path(tx, rx)[0]
            sh[f"{d_rx}_{yn}"] = float(20 * np.log10(abs(los + term(allp, tx, rx, r0, yaw)) / abs(los)))
    res["G2"] = sh
    res["G2_pass"] = bool(8 <= -sh["0.5_broadside"] <= 25 and -sh["1.5_broadside"] >= 3 and -sh["0.5_side_on"] <= -sh["0.5_broadside"])
    # G3 bistatic RCS median 0-150 deg
    rcs = []
    txv = np.array([0.0, 3.0, 1.0])
    for t in np.deg2rad(np.arange(0, 151, 5)):
        rxv = np.array([3 * np.sin(t), 3 * np.cos(t), 1.0])
        a, ki, li = H.free_space_path(txv, r0); b, e, lo = H.free_space_path(rxv, r0)
        S = sum(H.scatter_matrix([p], ki[None], -e[None], r0, 0.0, [li], [lo])[0, 0] for p in allp)
        rcs.append(10 * np.log10(4 * np.pi * (abs(S) * H.LAM / (4 * np.pi)) ** 2))
    res["G3_median_dBsm"] = float(np.median(rcs)); res["G3_pass"] = bool(-15 <= np.median(rcs) <= 5)
    # route response (free space) + breathing smoothness vs distance
    tx = np.array([2.5, 2.0, 1.3])
    st, dyn = [], []
    for x in np.arange(-3, 3.0001, 0.05):
        rx = np.array([x, 3.0, 0.8])
        st.append(abs(term(allp, tx, rx, r0)))
        if chest:          # non-rigid breathing: chest group displaced 4 mm along facing (+y)
            dyn.append(abs(term(chest, tx, rx, r0, delta=np.array([[0, 0, 0], [0, .004, 0]]))[1] - term(chest, tx, rx, r0, delta=np.array([[0, 0, 0], [0, .004, 0]]))[0]))
        else:              # H4-PO: rigid 4 mm translation of the whole body
            t2 = term(allp, tx, rx, r0, delta=np.array([[0, 0, 0], [0, .004, 0]])); dyn.append(abs(t2[1] - t2[0]))
    st, dyn = np.array(st), np.array(dyn)
    res["route_static_range_dB"] = float(np.ptp(20 * np.log10(st)))
    res["breathing_step_p95_dB_per_5cm"] = float(np.quantile(np.abs(np.diff(20 * np.log10(dyn))), .95))
    res["breathing_level_rel_static_dB_median"] = float(np.median(20 * np.log10(dyn / st)))
    return res


def convergence(builder):
    """Patch density lambda/8 vs lambda/12: |body term| change over 40 bistatic geometries (median dB)."""
    a, b = builder(H.LAM / 8), builder(H.LAM / 12)
    tx = np.array([2.5, 2.0, 1.3]); r0 = np.array([0, 0, 1.10])
    d = []
    for x in np.linspace(-3, 3, 40):
        rx = np.array([x, 3.0, 0.8])
        d.append(abs(20 * np.log10(abs(term(a, tx, rx, r0)) / abs(term(b, tx, rx, r0)))))
    return float(np.median(d))


def g4_inroom(body):
    """In-room 5 cm line (existing G4 cache, torso reference) p95 step of mean |body term|."""
    import h4po_dataset as D
    z = np.load("D:/kiroshi_cache/v6_next/gpua/G4line_proc_15.npz")
    line = np.array(json.loads(str(z["meta"]))["line_world"])
    parts = body[0] + body[1]
    mags = []
    for i in range(len(line)):
        ref = np.array([[line[i][0], line[i][1], 1.10]])
        b = D.body_window({0: z[f"inc/{3 * i + 1}"]}, {0: z[f"out/{3 * i + 1}"]}, ref, [(0, parts)], 0.0, np.zeros((1, 3)))[0]
        mags.append(np.abs(b).mean())
    return float(np.quantile(np.abs(np.diff(20 * np.log10(mags))), .95))


def main():
    out = {}
    for name, body, builder in (("H4PO_parts", h4po_parts(), lambda dl: H.body_model("parts", dl=dl)),
                                ("B2", b2_parts(), lambda dl: sum(b2_parts(dl=dl), []))):
        r = validate(body)
        r["convergence_lambda8_vs_12_median_dB"] = convergence(builder)
        r["G4_inroom_p95_step_dB"] = g4_inroom(body)
        r["n_patches"] = int(sum(len(p[2]) for p in body[0] + body[1]))
        out[name] = r
        print(name, json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items() if k != "G2"}), flush=True)
    b, h = out["B2"], out["H4PO_parts"]
    rule = dict(G2=b["G2_pass"], G3=b["G3_pass"], convergence=b["convergence_lambda8_vs_12_median_dB"] <= 1.0,
                G4_inroom=b["G4_inroom_p95_step_dB"] <= h["G4_inroom_p95_step_dB"] + 1.0, breathing_smooth=b["breathing_step_p95_dB_per_5cm"] <= 2.0)
    out["B2_rules"] = {k: bool(v) for k, v in rule.items()}
    out["primary_body"] = "B2" if all(rule.values()) else "H4PO_parts"
    (OUT / "BODY_VALIDATION.json").write_text(json.dumps(out, indent=1))
    print("rules", out["B2_rules"], "primary", out["primary_body"])


if __name__ == "__main__":
    main()

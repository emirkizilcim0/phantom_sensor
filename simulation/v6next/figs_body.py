"""Figures for the body research (CPU): GO vs PO along the route and over yaw; hybrid shadow profile and bistatic RCS.
    python simulation/v6next/figs_body.py -> slam_out/v6_next/02_body_research/fig_body_po_vs_go.png"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[2]
B = ROOT / "slam_out/v6_next/02_body_research"
V = ROOT / "slam_out/v6_next/03_body_validation"
r = json.loads((B / "B1_po_vs_go.json").read_text()); z = np.load(B / "B1_po_vs_go.npz")
h = json.loads((V / "B2_hybrid_po_validation.json").read_text())
db = lambda u: 20 * np.log10(np.maximum(np.abs(u), 1e-12))
fig, ax = plt.subplots(2, 2, figsize=(12, 8))
x = np.array(r["route_x"])
for name, key, st in (("tissue elliptic cylinder, PO", "ellcyl/route_po", "-"), ("same cylinder, 64-facet mesh, GO (Sionna-like)", "ellcyl_64/route_go", "o"),
                      ("wood box (body E), PO", "box_wood/route_po", "--"), ("wood box, GO", "box_wood/route_go", "x")):
    u = z[key + "/U"]; m = np.abs(u) > 0
    ax[0, 0].plot(x[m], db(u[m]), st, ms=3, label=name)
ax[0, 0].set(title="Body response along a 6 m receiver route (free space)", xlabel="receiver x (m)", ylabel="|scattered field| (dB, arb.)")
ax[0, 0].legend(fontsize=7)
y = np.array(r["yaw_deg"])
for name, key, st in (("cylinder PO", "ellcyl/yaw_po", "-"), ("64-facet GO", "ellcyl_64/yaw_go", "o"), ("box PO", "box_wood/yaw_po", "--")):
    u = z[key + "/U"]; m = np.abs(u) > 0
    ax[0, 1].plot(y[m], db(u[m]), st, ms=3, label=name)
ax[0, 1].set(title="Orientation sweep (fixed receiver)", xlabel="body yaw (deg)", ylabel="dB")
ax[0, 1].legend(fontsize=7)
off = np.array(h["V3_offsets_m"])
for k, lab in (("V3_shadow_cyl", "cylinder"), ("V3_shadow_parts", "multi-part body")):
    for y_, st in (("broadside", "-"), ("side_on", "--")):
        ax[1, 0].plot(off, h[k][y_]["profile"], st, label=f"{lab}, {y_}")
ax[1, 0].set(title="H4-PO shadow: 4 m link, body mid-link", xlabel="receiver lateral offset (m)", ylabel="excess loss (dB)")
ax[1, 0].legend(fontsize=7)
for k, lab in (("V4_bistatic_rcs_dBsm_cyl", "cylinder"), ("V4_bistatic_rcs_dBsm_parts", "multi-part body")):
    ax[1, 1].plot(h[k]["bistatic_angle_deg"], h[k]["rcs"], label=lab)
ax[1, 1].axhspan(-15, 5, color="0.9", label="gate G3 range")
ax[1, 1].set(title="H4-PO bistatic RCS (tissue)", xlabel="bistatic angle (deg)", ylabel="dBsm")
ax[1, 1].legend(fontsize=7)
fig.tight_layout(); fig.savefig(B / "fig_body_po_vs_go.png", dpi=130)
print("saved")

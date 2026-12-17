"""Export three OBJ sets and a scale drawing from the underlying triangles."""
from pathlib import Path
import sys

import numpy as np

from .phantom import export, make_body


def main(folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    for kind in ("screen", "compact", "segmented"):
        export(folder/kind, kind)
    fig = plt.figure(figsize=(10, 6), facecolor="#f7f9f9")
    ink = "#173246"
    fig.text(.055, .918, "Human geometry for Wi-Fi simulation", color=ink,
             size=20, weight="bold")
    fig.text(.055, .863, "Standing posture   /   1.72 m height   /   Geometry checks only",
             color="#476777", size=11)
    for i, (kind, yaw, label) in enumerate([("screen", 0, "Single surface"),
                                            ("compact", 24, "Closed · 54 edges"),
                                            ("segmented", 0, "Segmented · 16 parts")]):
        ax = fig.add_axes([.06 + i*.305, .185, .292, .593], facecolor="none")
        ax.set_xlim(-.52, .52)
        ax.set_ylim(-.02, 1.79)
        ax.set_aspect("equal")
        ax.axis("off")
        for z in [0., .5, 1., 1.5, 1.72]:
            ax.axhline(z,color="#cbdbde", lw=.85, zorder=0)
            if i == 0:
                ax.text(-.55, z, f"{z:g} m", color="#496777", ha="right", va="center", size=8)
        polys = []
        for part in make_body(kind, yaw):
            for tri in part.vertices[part.faces]:
                n = np.cross(tri[1]-tri[0], tri[2]-tri[0])
                if n[1] <= 1e-10:
                    continue
                light = float(n @ [-.48,.72,.49]) / np.linalg.norm(n)
                base = "#dd6436" if part.name in ("thorax","abdomen") else "#317d88" if kind == "segmented" else "#607c96"
                color = np.array(matplotlib.colors.to_rgb(base)) * (.8+.28*light)
                polys.append((tri[:,1].mean(),tri[:,[0,2]],color.clip(0,1)))
        polys.sort(key=lambda x: x[0])
        ax.add_collection(PolyCollection([t for _,t,_ in polys],facecolors=[c for _,_,c in polys],
                                         edgecolors="#f7f9f9", linewidths=.38))
        ax.text(0,-.14,label,ha="center",size=11,weight="bold",color=ink)
    fig.text(.055,.042,"Orange marks the chest and abdomen. Only the segmented body supports regional breathing motion.",
             size=10,color=ink)
    fig.savefig(folder/"body_preview.png", dpi=144)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1])

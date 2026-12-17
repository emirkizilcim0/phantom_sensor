"""Transfer 08 phase 3 (RULES P3-A1): historical-position pair matching on the SAME eligible pairs for every target
time (targets >= 1 m apart under every spec). Design A, existing walking data, same learner/folds/seeds. CPU.
    python simulation/v6next/t8p3_lags.py -> transfer_08_phase3/lags_matched.json"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "simulation/v6next")]
import t8p3_lib as L  # noqa: E402
import t8p2_learn as P2  # noqa: E402

SPECS = {"now": ("now",), "lag0.25": ("lag", .25), "lag0.5": ("lag", .5), "lag1": ("lag", 1.), "lag2": ("lag", 2.), "lag4": ("lag", 4.),
         "mean1": ("mean", 1.), "mean2": ("mean", 2.), "mean4": ("mean", 4.), "mean12": ("mean", 12.)}


def main():
    torch.set_num_threads(6)
    rows = P2.build("walk12")
    rooms = np.array([r["room"] for r in rows])
    Y = {k: np.stack([L.target(r, s) for r in rows]) for k, s in SPECS.items()}
    ok = set()
    for u in np.unique(rooms):
        g = np.flatnonzero(rooms == u)
        for a in range(len(g)):
            for b in range(a + 1, len(g)):
                if all(np.linalg.norm(Y[k][g[a]] - Y[k][g[b]]) >= 1 for k in SPECS):
                    ok.add((g[a], g[b]))
    res = dict(common_pairs=len(ok), specs=list(SPECS))
    for k, s in SPECS.items():
        full, recs = L.run(rows, "A", "natural", spec=s)
        matched = L.summarise(recs, keep=lambda a, b: (a, b) in ok)
        sh, rsh = L.run(rows, "A", "shuffled_csi", spec=s)
        res[k] = dict(unrestricted=full, matched=matched, shuffled_matched=L.summarise(rsh, keep=lambda a, b: (a, b) in ok))
        res[k]["matched_minus_shuffled"] = L.diff(matched, res[k]["shuffled_matched"])
        print(k, "matched", round(matched["mean"], 3), [round(c, 3) for c in matched["ci"]], matched["pairs"], "unrestricted", round(full["mean"], 3),
              "gain over shuffled", round(res[k]["matched_minus_shuffled"]["mean"], 3), flush=True)
    for k in SPECS:
        if k != "now":
            res[f"{k}_minus_now_matched"] = L.diff(res[k]["matched"], res["now"]["matched"])
    (L.OUT / "lags_matched.json").write_text(json.dumps(res, indent=1, default=float))
    print({k: (round(res[k]["mean"], 3), [round(c, 3) for c in res[k]["ci"]]) for k in res if k.endswith("_minus_now_matched")})


if __name__ == "__main__":
    main()

"""Transfer 05: causal T4 proposals at every prefix (CPU). Prefix k uses ONLY the online map after listen k,
centred on the current stop for k <= 2 and on c for k >= 3 (k = 5 is exactly the T4 proposal set).
    python simulation/v6next/t5_props.py -> transfer_05/run/props_{train,val,test}.npz"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation"), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
import t2_lib as TL  # noqa: E402
from t4_floor import Screen, S  # noqa: E402
from t4_rooms import read  # noqa: E402

BASE = ROOT / "slam_out/v6_next"
RUN = BASE / "transfer_05/run"
T2C = Path("D:/kiroshi_cache/v6_next/transfer_02")


def light(name):
    """maps [5,3,96,96], stops [5,2] (model frame), tx [2], t_end [5] without loading radio paths."""
    for d in ("transfer_05", "transfer_04"):
        rr = read(BASE / d / "rooms.json")
        if name in rr:
            r = rr[name]; st = r["routes"]["DIV5"]["stops"]
            maps = np.load(BASE / d / "buildings" / f"maps_{name}.npz")["DIV5"]
            win = r["routes"]["DIV5"]["windows"]
            return maps, np.array([r["stops"][s] for s in st]) - TL.SHIFT, np.array(r["tx"]) - TL.SHIFT, np.array([w["k1"] for w in win]) / 100.
    r = read(BASE / "transfer_02/manifest.json")["rooms"][name]
    st = r["routes"]["DIV5"]["stops"]
    win = r["routes"]["DIV5"]["windows"]
    return (np.load(T2C / f"maps_{name}.npz")["DIV5"], np.array([r["stops"][s] for s in st]) - TL.SHIFT,
            np.array(r["tx"]) - TL.SHIFT, np.array([w["k1"] for w in win]) / 100.)


def centre_stop(k):
    return min(k, 2)                                         # k is 0-based prefix index


@torch.no_grad()
def proposals(screen, weight, maps, stops):
    P, Z = [], []
    for k in range(5):
        m, d = S.center(maps[k], stops[centre_stop(k), 0])
        a, g = screen.encode(torch.tensor(m[None]).float())
        p, z = screen.candidates(a, g, weight)
        P.append(p[0].numpy() + d); Z.append(z[0].numpy())
    return np.stack(P), np.stack(Z)


def main():
    torch.set_num_threads(4)
    screen = Screen(); weight = read(BASE / "transfer_04/floor_selection.json")["weight"]
    for part in ("val", "train", "test"):
        names = list(np.load(RUN / f"missions_{part}.npz")["names"])
        out = dict(names=np.array(names), props=[], prior=[], stops=[], tx=[], t_end=[])
        for n in names:
            maps, st, tx, te = light(n)
            p, z = proposals(screen, weight, maps, st)
            for k, v in (("props", p), ("prior", z), ("stops", st), ("tx", tx), ("t_end", te)):
                out[k].append(v)
        out = {k: np.array(v) for k, v in out.items()}
        np.savez_compressed(RUN / f"props_{part}.npz", **out)
        print(part, out["props"].shape, flush=True)
    # equivalence with the T4 placement path (last map, centred on c) for the T4 room set
    t4 = dict(np.load(BASE / "transfer_04/val.npz"))
    v = dict(np.load(RUN / "props_val.npz"))
    idx = [list(t4["names"]).index(n) for n in v["names"]]
    diff = float(np.abs(v["props"][:, 4] - t4["proposals"][idx]).max()); dz = float(np.abs(v["prior"][:, 4] - t4["prior"][idx]).max())
    (RUN / "props_check.json").write_text(json.dumps(dict(final_prefix_vs_T4_val_proposals_max_diff=diff, prior_max_diff=dz), indent=1))
    print("final-prefix vs T4", diff, dz)
    assert diff < 1e-4 and dz < 1e-4


if __name__ == "__main__":
    main()

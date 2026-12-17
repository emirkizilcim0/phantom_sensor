"""Transfer 05 ablation V on test (once): validity-aware proposals (beta from validation) with map-only and
fusion decisions, versus the T4 proposals. Validity labels of test centres are used for the AUDIT only.
    python simulation/v6next/t5_eval_v.py -> transfer_05/scores_V.json"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation"), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
import t5_model as TM  # noqa: E402
from t5_eval import rate_s, boot, metrics  # noqa: E402


def with_props(d, P):
    d = dict(d)
    r = d["room"]
    d["props"], d["prior"] = P["props"][r].astype(np.float32), P["prior"][r].astype(np.float32)
    d["hits"] = np.linalg.norm(d["props"] - d["y"][:, :, None], axis=-1) < 2.0
    return d


def main():
    torch.set_num_threads(4)
    sel = json.loads((TM.OUT / "selection.json").read_text())
    nets = TM.load_nets(sel["tags"]["temporal"], "cpu")
    trust = TM.Trust(); trust.load_state_dict(torch.load(TM.CK / "trust.pt", weights_only=True)["state"]); trust.eval()
    gT = sel["gains"]["temporal"]["experimental"]
    res = {}
    for part in ("val", "test"):
        base = TM.load(part, ("natural",))
        lab = np.load(TM.RUN / f"valid_{part}.npy")
        out = {}
        for tag, f in (("T4", f"props_{part}.npz"), ("V", f"props_{part}_V.npz")):
            P = dict(np.load(TM.RUN / f))
            d = with_props(base, P)
            s = TM.score(nets, d, "natural", "cpu")
            with torch.no_grad():
                lg, _ = trust(*(torch.as_tensor(d[k]) for k in ("natural",)), torch.as_tensor(s), torch.as_tensor(d["prior"]), torch.as_tensor(d["t"]))
            ch = {"map": d["prior"].argmax(-1), "fixed": (d["prior"] + gT * s).argmax(-1), "trust": lg.numpy()[..., :3].argmax(-1)}
            hit = {k: np.take_along_axis(d["hits"], c[..., None], -1)[..., 0].astype(float) for k, c in ch.items()}
            if "idx" in P:
                vidx = P["idx"]
            else:                                                                # T4 proposals' cell index on the Screen grid
                import t3_search
                C = t3_search.cells("cpu").numpy()
                dx = np.array([[[int(round(P["stops"][r][min(k, 2), 0] / .15)) * .15, 0] for k in range(5)] for r in range(len(P["names"]))])
                vidx = np.linalg.norm((P["props"] - dx[:, :, None])[..., None, :] - C, axis=-1).argmin(-1)
            valid = np.take_along_axis(lab, vidx.reshape(len(lab), 5, 3), -1)    # [R,5,3] audit labels
            r = {}
            for k in range(5):
                y = d["y"][:, k]; ii = np.arange(len(y))
                r[f"k{k + 1}"] = dict(coverage3=float(rate_s(d["hits"][:, k].any(-1).astype(float), y, ii)),
                                      centres_valid=float(valid[:, k].mean()), first_centre_valid_map=float(valid[d["room"], k][ii, ch["map"][:, k]].mean()),
                                      **{f"hit_{c}": float(rate_s(h[:, k], y, ii)) for c, h in hit.items()},
                                      **{f"{c}_metrics": metrics(d, k, ch[c][:, k]) for c in ("map", "trust")})
            out[tag] = dict(r=r, hit=hit, cov=d["hits"].any(-1).astype(float))
        rooms = base["building"]; y = base["y"][:, 4]
        res[part] = dict(T4=out["T4"]["r"], V=out["V"]["r"],
                         k5_V_vs_T4=dict(map_hit=dict(diff=float(rate_s(out["V"]["hit"]["map"][:, 4], y, np.arange(len(y))) - rate_s(out["T4"]["hit"]["map"][:, 4], y, np.arange(len(y)))),
                                                      ci=boot(out["V"]["hit"]["map"][:, 4], out["T4"]["hit"]["map"][:, 4], y, rooms)),
                                         trust_hit=dict(diff=float(rate_s(out["V"]["hit"]["trust"][:, 4], y, np.arange(len(y))) - rate_s(out["T4"]["hit"]["map"][:, 4], y, np.arange(len(y)))),
                                                        ci=boot(out["V"]["hit"]["trust"][:, 4], out["T4"]["hit"]["map"][:, 4], y, rooms)),
                                         coverage=dict(diff=float(rate_s(out["V"]["cov"][:, 4], y, np.arange(len(y))) - rate_s(out["T4"]["cov"][:, 4], y, np.arange(len(y)))),
                                                       ci=boot(out["V"]["cov"][:, 4], out["T4"]["cov"][:, 4], y, rooms))))
    (TM.OUT / "scores_V.json").write_text(json.dumps(res, indent=1))
    for p in res:
        print(p, "k5 T4", {k: round(v, 4) for k, v in res[p]["T4"]["k5"].items() if not isinstance(v, dict)})
        print(p, "k5 V ", {k: round(v, 4) for k, v in res[p]["V"]["k5"].items() if not isinstance(v, dict)})
        print(p, res[p]["k5_V_vs_T4"])


if __name__ == "__main__":
    main()

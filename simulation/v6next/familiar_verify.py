"""CPU audit and exploratory paired intervals. No simulation or fitting."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from familiar_score import OUT, norm
from familiar_fusion import Gate, EXPERTS, R


def read(filename):
    return json.loads((OUT / filename).read_text())


def paired(d, area, name, mask):
    """Paired source-cluster bootstrap. Retain every draw and position together."""
    a = area[mask]
    err = lambda k: norm(d[k][mask] - d["tgt"][mask])
    base, actual, wrong = map(err, ("geometry", name, name + "_swap"))
    dist = lambda k: norm(d[k][mask] - d["alt"][mask])
    toward = dist(name + "_swap") < dist(name)
    def stats(ix):
        return np.array([np.median(base[ix]) - np.median(actual[ix]),
                         (actual[ix] <= 1).mean() - (base[ix] <= 1).mean(),
                         np.median(wrong[ix]) - np.median(actual[ix]), toward[ix].mean()])
    ids = [np.flatnonzero(a == g) for g in np.unique(a)]
    draws = np.random.default_rng(1181).integers(len(ids), size=(4000, len(ids)))
    ci = np.quantile([stats(np.concatenate([ids[j] for j in pick])) for pick in draws], [.025,.975], axis=0)
    return dict(zip(["median_gain_m", "within1_gain", "swap_penalty_m", "toward"],
                    np.column_stack([stats(slice(None)), ci.T]).tolist()))


@torch.inference_mode()
def verify():
    torch.set_num_threads(2)
    setup, split = read("setup.json"), read("split.json")
    meta = read("selection.json")
    for k, sha in setup.items():
        if isinstance(sha,str):
            path = Path(__file__).with_name(k) if k.endswith(".py") else OUT/k
            assert hashlib.sha256(path.read_bytes()).hexdigest() == sha, k
    for model in R.KINDS:
        ck = torch.load(OUT/"models"/(model+".pt"), weights_only=True, map_location="cpu")
        R.Localizer(model).load_state_dict(ck["state"])
        assert ck["val"] == meta["val"][model] == min(x["val"] for x in read("curve_"+model+".json"))
    assert set(split) == set(read("../gpub/runs_done.json")["info"]["train_rooms"])
    with np.load(OUT/"late/oof.npz") as oof:
        ri, q, fold = oof["ri"],oof["q"],oof["folds"]
        assert np.isfinite(oof["xy"]).all() and len(q)==3840
        for i,s in enumerate(split.values()):
            used = s["train"] + s["val"] + s["test"]
            assert len(set(used)) == len(used) and not set(used).intersection(s["blocked"]+s["visible"])
            assert set(q[ri==i])==set(s["train"])
            for j,k in enumerate(s["train"]):
                take = (ri==i)&(q==k)
                assert take.sum()==24 and np.all(fold[take]==j%4)
    result = {}
    for part in ["l1","l2"]:
        with np.load(OUT/(part+".npz")) as orig, np.load(OUT/"late"/(part+".npz")) as late:
            d = {**dict(orig), **dict(late)}
        assert all(np.isfinite(x).all() for x in d.values())
        assert hashlib.sha256(d["rows"].tobytes()).hexdigest()==setup[part]["digest"]
        ri,q,donor,m = d["rows"][:,:4].astype(int).T
        for i,s in enumerate(split.values()):
            ids = s["train" if part=="l1" else "test"]
            for j in ids:
                for v in (q, donor):
                    ix = (ri==i)&(v==j)
                    assert np.all(np.bincount(m[ix], minlength=3)==(2 if part=="l1" else 4))
                assert np.allclose(d["alt"][(ri==i)&(donor==j)],d["tgt"][(ri==i)&(q==j)][0])
        assert norm(d["alt"]-d["tgt"]).min() >= 1 - 1e-5
        for n in [2,3]:
            gate = Gate(n).eval()
            gate.load_state_dict(torch.load(OUT/"late"/f"gate{n}.pt",weights_only=True,map_location="cpu"))
            for suffix in ([""] if n==2 else ["","_swap","_off"]):
                x = np.stack([d[k+suffix if k=="v6" else k] for k in EXPERTS[:n]],1)
                pred = gate(torch.from_numpy(x)).numpy()
                assert np.allclose(pred,d["context" if n==2 else "fusion"+suffix],atol=1e-6)
        area = np.array([list(split.values())[i]["area"] for i in ri])
        result[part] = {}
        for k in ("v6","fusion"):
            table = {}
            for j,group in enumerate(["breathing","sway","shift","all"]):
                if part=="l1" and group!="all":
                    continue
                table[group] = paired(d,area,k,m==j if j<3 else m>=0)
            result[part][k]=table
            print(part,k,table["all"])
    curve = read("strength/curve.json")
    for level,group in curve.items():
        with np.load(OUT/"strength"/f"level_{level}.npz") as f:
            assert f["xy"].shape == (384,2)
            for model in ["simple","v6enc","mixed"]:
                err = norm(f[model]-f["xy"])
                assert np.isclose(np.median(err),group[model]["median"])
                assert np.isclose((err<=1).mean(),group[model]["within1"])
    jobs = [json.loads(x) for x in (OUT/"gpu.jsonl").read_text().splitlines()]
    assert len(jobs)==6 and all(a["id"]==b["id"] and b["how"]=="ok" for a,b in zip(jobs[::2],jobs[1::2]))
    result["gpu_seconds"] = sum(x["seconds"] for x in jobs[1::2])
    assert result["gpu_seconds"] <= 900
    result["intervals"] = "point estimate, lower and upper 95% limits resampling seven source groups"
    (OUT/"audit.json").write_text(json.dumps(result,indent=2))
    print("Audit passed",result["gpu_seconds"])


if __name__=="__main__":
    verify()

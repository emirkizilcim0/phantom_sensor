"""Learned identity linking for the multi-person system (6 Dec, evening).

Question the network answers: "is this person (reported in the current scan) the same person as that one
(reported in one of the last ~2 s)?" It replaces the hand rule "closest within 2 m".

Data: the frozen presence / localization / fusion networks run through training builds exactly as at run time;
each reported peak gets the id of the true person within 0.75 m (or "no one"). Candidates for every reported
peak are the people reported in the last 11 scans (the latest report of each), as a tracker would hold them.
Features of a (peak, candidate) pair: distance to the candidate from the peak's own "where was I one scan ago"
and from its position, how old the candidate is, both scores and visibilities, how many peaks / candidates
there are, and how this candidate ranks among the others for this peak (closest? gap to the next one).

    python -m models.id_link data            # training + validation pairs (D:/kiroshi_cache/id_link_*.npz)
    python -m models.id_link train           # slam_out/id_link.pt
    python -m models.id_link evaluate        # ID switches on validation builds: hand rule vs network
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

CK = Path("slam_out/id_link.pt")
CACHE = Path("D:/kiroshi_cache")
MEMORY = 11                  # scans (~2 s) a person not reported is still remembered
GATE = 3.0                   # m: farther candidates are not considered at all
LABEL_M = 2.0                # m: a reported peak belongs to the true person within this distance (v1: 0.75 m
                             # taught the network not to link hidden people, whose estimates are looser)
NF = 14


def pair_features(peak, cands, n_peaks):
    """peak: (x, y, score, pvis, prev_x, prev_y); cands: list of dict(xy, score, pvis, age).
    Returns [len(cands), NF] features."""
    if not cands:
        return np.zeros((0, NF), np.float32)
    xy = np.array([c["xy"] for c in cands], float)
    age = np.array([c["age"] for c in cands], float)
    ref = np.where((age == 1)[:, None], peak[None, 4:6], peak[None, :2])
    d_ref = np.linalg.norm(xy - ref, axis=1)
    d_now = np.linalg.norm(xy - peak[None, :2], axis=1)
    order = np.argsort(d_ref)
    rank = np.empty(len(cands)); rank[order] = np.arange(len(cands))
    best = d_ref[order[0]]
    second = d_ref[order[1]] if len(cands) > 1 else GATE
    gap = np.where(rank == 0, second - best, d_ref - best)
    sc = np.array([c["score"] for c in cands]); pv = np.array([c["pvis"] for c in cands])
    f = np.c_[d_ref, d_now, np.log1p(age), sc, pv, np.full(len(cands), peak[2]), np.full(len(cands), peak[3]),
              np.abs(sc - peak[2]), np.abs(pv - peak[3]), np.full(len(cands), n_peaks) / 4.0,
              np.full(len(cands), len(cands)) / 4.0, rank == 0, np.minimum(gap, GATE), d_ref / (age + 1.0)]
    return f.astype(np.float32)


class LinkNet(nn.Module):
    def __init__(self, hid=48):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(NF, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, 1))

    def forward(self, x):
        return self.net(x)[..., 0]


# --------------------------------------------------------------------------- run-time linker
class Linker:
    """Holds the people of the last ~2 s; gives each reported peak an ID. ``net`` None = the hand rule
    (closest within 2 m, as installed on 6 Dec)."""

    def __init__(self, net=None, threshold=0.5):
        self.net, self.threshold = net, threshold
        self.tracks, self.next_id = [], 1

    def step(self, pk):
        cands = [t for t in self.tracks]
        ids = [None] * len(pk)
        free = set(range(len(cands)))
        pairs = []
        for a, p in enumerate(pk):
            if not cands:
                break
            if self.net is None:
                ref_xy = [p[4:6] if c["age"] == 1 else p[:2] for c in cands]
                for j, c in enumerate(cands):
                    d = float(np.linalg.norm(c["xy"] - ref_xy[j]))
                    if d < 2.0:
                        pairs.append((-d, a, j))           # closest first
            else:
                f = pair_features(p, cands, len(pk))
                with torch.no_grad():
                    prob = torch.sigmoid(self.net(torch.from_numpy(f))).numpy()
                d = np.linalg.norm(np.array([c["xy"] for c in cands]) - p[None, :2], axis=1)
                for j in range(len(cands)):
                    if prob[j] >= self.threshold and d[j] < GATE:
                        pairs.append((float(prob[j]), a, j))  # most likely first
        for _, a, j in sorted(pairs, reverse=True):
            if ids[a] is None and j in free:
                ids[a] = cands[j]["id"]
                free.discard(j)
        new = []
        for a, p in enumerate(pk):
            if ids[a] is None:
                ids[a], self.next_id = self.next_id, self.next_id + 1
            new.append(dict(id=ids[a], xy=np.asarray(p[:2], float), score=float(p[2]), pvis=float(p[3]), age=1))
        kept = [dict(c, age=c["age"] + 1) for j, c in enumerate(cands) if j in free and c["age"] + 1 <= MEMORY]
        self.tracks = new + kept
        return ids


def load_linker(ck=CK):
    if not Path(ck).is_file():
        return Linker()
    cfg = torch.load(ck, map_location="cpu", weights_only=True)
    net = LinkNet(cfg["hid"])
    net.load_state_dict(cfg["weights"])
    return Linker(net.eval(), float(cfg["threshold"]))


# --------------------------------------------------------------------------- data
def reported_peaks(m, nets, device):
    """Exactly the run-time outputs: per scan the reported peaks (strongest first, as many as fusion counts)."""
    from models.multi_frames import JOINT
    from models.multi_person_nets import fusion_features, peaks, run_mission
    pres, loc, fusion, bias = nets
    pl = run_mission(pres, m, device)
    center, off, vis, disp = run_mission(loc, m, device)
    pk = [peaks(center[i], off[i], vis[i], disp[i], m.grid.origin, k=8) for i in range(m.n)]
    x = np.stack([fusion_features(pl[i], pk[i], m.vec[i]) for i in range(m.n)])
    with torch.no_grad():
        fl = fusion(torch.from_numpy(x)[None].to(device))[0][0].cpu()
    fl[:, 0] += bias
    ns = [sum(JOINT[int(j)]) for j in fl.argmax(-1).numpy()]
    return [p[:n] for p, n in zip(pk, ns)]


def truth_ids(m, rep):
    """Per scan: the true person index of every reported peak (-1 = nobody within LABEL_M)."""
    from models.multi_person_nets import match
    out = []
    for i, p in enumerate(rep):
        lab = np.full(len(p), -1)
        here = np.flatnonzero(m.status[i] > 0)
        if len(p) and len(here):
            for a, b, d in match(p[:, :2], m.people[i, here], LABEL_M):
                lab[a] = here[b]
        out.append(lab)
    return out


def mission_pairs(rep, lab):
    """(features, same-person label) for every reported peak against the people of the last MEMORY scans."""
    X, Y = [], []
    hist = {}                                              # key -> dict(xy, score, pvis, last scan, truth)
    for i, (p, lb) in enumerate(zip(rep, lab)):
        cands = [dict(c, age=i - c["t"]) for c in hist.values() if 1 <= i - c["t"] <= MEMORY]
        for a in range(len(p)):
            if cands:
                f = pair_features(p[a], cands, len(p))
                y = np.array([(lb[a] >= 0) and (c["truth"] == lb[a]) for c in cands], np.float32)
                X.append(f); Y.append(y)
        for a in range(len(p)):                              # the latest report of each true person (or each
            key = int(lb[a]) if lb[a] >= 0 else f"f{i}_{a}"  # false peak on its own)
            hist[key] = dict(xy=p[a, :2].astype(float), score=float(p[a, 2]), pvis=float(p[a, 3]), t=i,
                             truth=int(lb[a]))
        hist = {k: v for k, v in hist.items() if i - v["t"] < MEMORY}
    if not X:
        return np.zeros((0, NF), np.float32), np.zeros(0, np.float32)
    return np.concatenate(X), np.concatenate(Y)


def _nets(device):
    from models.multi_person_nets import FUSION_CK, FusionMP, load_net
    f = torch.load(FUSION_CK, map_location="cpu", weights_only=True)
    fu = FusionMP(int(f.get("hidden", 48)))
    fu.load_state_dict(f["weights"])
    return (load_net("presence").to(device), load_net("localization").to(device), fu.to(device).eval(),
            float(f["nobody_bias"]))


def make_data(args):
    from models.eval_mp import load_build
    from models.multi_frames import names_of
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nets = _nets(device)
    t0 = time.time()
    for role, tags in (("train", ("t0",)), ("validation", ("clear", "harsh0"))):
        names = names_of(role)
        if role == "train":                                  # all multi-person missions + some single-person ones
            multi = [n for n in names if n.startswith("multi_")]
            single = [n for n in names if not n.startswith("multi_")]
            names = multi + list(np.random.default_rng(3).permutation(single)[:args.single])
        X, Y = [], []
        for n in names:
            for tag in tags:
                m = load_build(n, tag)
                if m is None:
                    continue
                rep = reported_peaks(m, nets, device)
                x, y = mission_pairs(rep, truth_ids(m, rep))
                X.append(x); Y.append(y)
            print(f"{role} {n}: {sum(len(y) for y in Y)} pairs so far ({time.time() - t0:.0f} s)", flush=True)
        X, Y = np.concatenate(X), np.concatenate(Y)
        np.savez(CACHE / f"id_link_{role}.npz", x=X, y=Y)
        print(f"{role}: {len(Y)} pairs, {Y.mean():.1%} same person", flush=True)


def train(args):
    torch.manual_seed(0)
    tr, va = np.load(CACHE / "id_link_train.npz"), np.load(CACHE / "id_link_validation.npz")
    xt, yt = torch.from_numpy(tr["x"]), torch.from_numpy(tr["y"])
    xv, yv = torch.from_numpy(va["x"]), torch.from_numpy(va["y"])
    net = LinkNet(args.hid)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    pos = float(yt.mean())
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / max(pos, 1e-3)))
    best = None
    for ep in range(args.epochs):
        net.train()
        perm = torch.randperm(len(yt))
        for s in range(0, len(yt), 1024):
            idx = perm[s:s + 1024]
            loss = lossf(net(xt[idx]), yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            pv = torch.sigmoid(net(xv))
            vl = nn.functional.binary_cross_entropy(pv.clamp(1e-6, 1 - 1e-6), yv).item()
            acc = ((pv >= 0.5).float() == yv).float().mean().item()
        if best is None or vl < best[0]:
            best = (vl, {k: v.clone() for k, v in net.state_dict().items()}, ep)
        print(f"  epoch {ep:2d} loss {loss.item():.4f} validation BCE {vl:.4f} accuracy {acc:.4f}", flush=True)
    net.load_state_dict(best[1])
    torch.save(dict(kind="id_link_v1", hid=args.hid, weights=net.state_dict(), threshold=0.5, epoch=best[2],
                    validation_bce=best[0]), args.checkpoint)
    print(f"saved {args.checkpoint} (epoch {best[2]}, validation BCE {best[0]:.4f})", flush=True)


def id_switches(linker_factory, missions):
    """ID switches per matched person-minute and IDs per true appearance (same measure as on 6 Dec)."""
    from models.multi_person_nets import BURN, match
    sw = ms = nids = app = 0
    for m, rep in missions:
        lk = linker_factory()
        last = {}
        for i, p in enumerate(rep):
            ids = lk.step(p)
            here = np.flatnonzero(m.status[i] > 0)
            if i < BURN or not len(p) or not len(here):
                continue
            for a, b, d in match(p[:, :2], m.people[i, here], 1.0):
                person = int(here[b])
                if person in last and last[person] != ids[a]:
                    sw += 1
                last[person] = ids[a]
                ms += 1
        nids += lk.next_id - 1
        app += int(((m.status[1:] > 0) & (m.status[:-1] == 0)).sum() + (m.status[0] > 0).sum())
    return dict(switches_per_person_minute=round(sw / max(ms * 0.1818 / 60, 1e-9), 2),
                switch_per_scan=round(sw / max(ms, 1), 4), ids_per_appearance=round(nids / max(app, 1), 2))


def evaluate(args):
    from models.eval_mp import load_build
    from models.multi_frames import names_of
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nets = _nets(device)
    missions = []
    for n in [n for r in args.roles.split(",") for n in names_of(r)]:
        for tag in args.tags.split(","):
            m = load_build(n, tag)
            if m is not None:
                missions.append((m, reported_peaks(m, nets, device)))
    out = {"hand rule (2 m, 2 s memory)": id_switches(Linker, missions)}
    if CK.is_file():
        for th in [float(x) for x in args.thresholds.split(",")]:
            out[f"network, threshold {th}"] = id_switches(lambda th=th: Linker(load_linker().net, th), missions)
    for k, v in out.items():
        print(f"{k:32s} {json.dumps(v)}", flush=True)
    Path("slam_out/id_link_evaluation.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["data", "train", "evaluate"])
    ap.add_argument("--single", type=int, default=20, help="single-person training missions added")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--hid", type=int, default=48)
    ap.add_argument("--checkpoint", type=Path, default=CK)
    ap.add_argument("--tags", default="clear,harsh0")
    ap.add_argument("--thresholds", default="0.1,0.2,0.3,0.5")
    ap.add_argument("--roles", default="validation", help="which missions: validation, or the test sets")
    a = ap.parse_args()
    {"data": make_data, "train": train, "evaluate": evaluate}[a.cmd](a)

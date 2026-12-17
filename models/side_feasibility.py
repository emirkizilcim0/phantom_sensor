"""Left-vs-right feasibility test (13 Dec 2026). Rule: slam_out/feasibility/rule.txt.

Does one Wi-Fi link say WHICH SIDE of the Tx-robot line a person is on, beyond what the map says? One sample per
robot stop of every one-person simulated mission (datasets/robot_rx); the label (truth, scoring only) is the side
of the person relative to the line Tx -> robot. The same gradient-boosting classifier gets different input sets
(A map / B shuffled Wi-Fi / C Wi-Fi / C0 Wi-Fi without map / D three stops / E true detours from three stops).

    python -m models.side_feasibility features     -> D:/kiroshi_cache/side_feasibility.pkl
    python -m models.side_feasibility test         -> slam_out/feasibility/result.json
    python -m models.side_feasibility multistop    -> slam_out/feasibility/multistop.json
"""
from __future__ import annotations

import glob
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

STORE = Path("D:/kiroshi_cache/side_feasibility.pkl")
OUT = Path("slam_out/feasibility/result.json")
MIN_OFF = 0.5                      # person at least this far from the line (else the side is ambiguous)
BANDS = ((0.1, 0.7), (0.7, 3.0), (3.0, 12.0))


def roles():
    """Mission -> 'train' / 'test' (official roles; small rooms and unknown test-like names are test)."""
    from models.tracking_common_names import TEST, UNSEEN
    r = {n: "test" for n in TEST + UNSEEN}
    for f in ("slam_out/multi_missions.json", "slam_out/step2_missions.json"):
        if Path(f).is_file():
            for j in json.loads(Path(f).read_text()):
                r[j["name"]] = "test" if j["role"].startswith("test") else "train"
    return r


def csi_features(amp, fs):
    """Reference-free features of one stop's CSI amplitude [T, 52]: normalised per-subcarrier shape, temporal
    variation and the power in three frequency bands (breathing / slow motion / walking)."""
    a = amp.astype(np.float64)
    mean = a.mean(0) + 1e-6
    shape = mean / mean.mean()
    x = a / mean - 1.0
    std = x.std(0)
    spec = np.abs(np.fft.rfft(x - x.mean(0), axis=0)) ** 2
    f = np.fft.rfftfreq(len(x), 1.0 / fs)
    bands = [np.log10(spec[(f >= lo) & (f < hi)].mean(0) + 1e-9) for lo, hi in BANDS]
    return np.concatenate([shape, np.log10(std + 1e-6)] + bands).astype(np.float32)


def side_and_frame(tx, rx, p):
    """Signed distance of p from the line tx -> rx (left > 0)."""
    u = (rx - tx) / max(np.linalg.norm(rx - tx), 1e-6)
    d = p - tx
    return float(u[0] * d[1] - u[1] * d[0])


def to_link(tx, rx, q):
    """Point q in link coordinates: tx at the origin, rx on +x."""
    u = (rx - tx) / max(np.linalg.norm(rx - tx), 1e-6)
    d = np.asarray(q, float) - tx
    return np.array([u[0] * d[0] + u[1] * d[1], u[0] * d[1] - u[1] * d[0]])


def visible_from(occ, origin, res, rx, rays=360, rmax=7.0):
    """Cells of the grid that a sensor at rx sees (2-D ray march until an occupied cell)."""
    h, w = occ.shape
    seen = np.zeros_like(occ, bool)
    steps = np.arange(0.0, rmax, res * 0.7)
    for a in np.linspace(0, 2 * np.pi, rays, endpoint=False):
        xs, ys = rx[0] + steps * np.cos(a), rx[1] + steps * np.sin(a)
        j, i = ((xs - origin[0]) / res).astype(int), ((ys - origin[1]) / res).astype(int)
        ok = (i >= 0) & (i < h) & (j >= 0) & (j < w)
        i, j = i[ok], j[ok]
        hit = np.flatnonzero(occ[i, j])
        stop = hit[0] if len(hit) else len(i)
        seen[i[:stop], j[:stop]] = True
    return seen


def map_features(d, tx, rx, seen):
    """Floor, walls and floor hidden from the robot on each side of the line, within 3 m and 6 m of the robot."""
    res, origin = float(d["res"]), np.asarray(d["origin"], float)
    h, w = d["occ"].shape
    X, Y = np.meshgrid(origin[0] + (np.arange(w) + 0.5) * res, origin[1] + (np.arange(h) + 0.5) * res)
    u = (rx - tx) / max(np.linalg.norm(rx - tx), 1e-6)
    s = u[0] * (Y - tx[1]) - u[1] * (X - tx[0])
    r = np.hypot(X - rx[0], Y - rx[1])
    floor, wall = d["floor"] & ~d["occ"], d["occ"]
    out = []
    for rad in (3.0, 6.0):
        near = r <= rad
        for side in (s > 0, s < 0):
            m = near & side
            out += [float((floor & m).sum()), float((wall & m).sum()), float((floor & m & ~seen).sum())]
    out = np.asarray(out) * res * res
    return np.r_[out, out[0:3] - out[3:6], out[6:9] - out[9:12]].astype(np.float32)


def mission_samples(path):
    name = Path(path).stem
    try:
        d = np.load(path, allow_pickle=True)
        if "sense_csi" not in d.files or ("n_people" in d.files and int(d["n_people"]) != 1):
            return name, []
        tx = np.asarray(d["tx"], float)[:2]
        fs = int(d["fs"]) if "fs" in d.files else 100
        res, origin, occ = float(d["res"]), np.asarray(d["origin"], float), d["occ"]
        lens = d["sense_len"] if "sense_len" in d.files else np.full(len(d["sense_csi"]), d["sense_csi"].shape[1])
        out = []
        for k in range(len(d["sense_csi"])):
            n = int(lens[k])
            rx = np.asarray(d["stop_patrol_pose"][k], float)[:2]
            pres = d["sense_human_present"][k][:n]
            xy = d["sense_human_xy"][k][:n]
            feats = csi_features(d["sense_csi"][k][:n], fs)
            seen = visible_from(occ, origin, res, rx)
            sample = dict(mission=name, stop=k, tx=tx, rx=rx, csi=feats, map=map_features(d, tx, rx, seen),
                          link=float(np.linalg.norm(rx - tx)), present=bool(pres.mean() > 0.9))
            if sample["present"]:
                p = xy[pres].mean(0)
                offs = np.array([side_and_frame(tx, rx, q) for q in xy[pres][::10]])
                i, j = int((p[1] - origin[1]) / res), int((p[0] - origin[0]) / res)
                hidden = not (0 <= i < occ.shape[0] and 0 <= j < occ.shape[1] and seen[i, j])
                sample.update(person=p.astype(np.float32), spread=float(np.linalg.norm(xy[pres].std(0))),
                              side=int(np.sign(np.median(offs))), clean=bool((np.sign(offs) == np.sign(np.median(offs))).mean() >= 0.9
                                                                           and abs(np.median(offs)) >= MIN_OFF),
                              hidden=bool(hidden))
            out.append(sample)
        return name, out
    except Exception as e:                                       # noqa: BLE001 - report and skip a broken file
        return name, f"skipped: {e}"


def features():
    files = sorted(glob.glob("datasets/robot_rx/*.npz"))
    allr = roles()
    data = []
    with ProcessPoolExecutor(3) as ex:
        for name, s in ex.map(mission_samples, files, chunksize=4):
            if isinstance(s, str):
                print(name, s, flush=True)
                continue
            for x in s:
                x["role"] = "test" if name.startswith("small_") else allr.get(name, "train")
            data += s
    STORE.parent.mkdir(parents=True, exist_ok=True)
    with open(STORE, "wb") as fh:
        pickle.dump(data, fh)
    print("saved", STORE, len(data), "stops", flush=True)


def build(data):
    """Rows for every input set. D / E need the 2 previous stops of the same mission with the person < 1 m away."""
    by_m = {}
    for x in data:
        by_m.setdefault(x["mission"], {})[x["stop"]] = x
    rows = []
    for x in data:
        if not x["present"] or not x["clean"]:
            continue
        geo = np.r_[x["link"]].astype(np.float32)
        r = dict(mission=x["mission"], role=x["role"], y=int(x["side"] > 0), hidden=x["hidden"],
                 A=np.r_[geo, x["map"]], C_csi=x["csi"], C0=np.r_[geo, x["csi"]])
        prev = [by_m[x["mission"]].get(x["stop"] - s) for s in (1, 2)]
        if all(p is not None and p["present"] and np.linalg.norm(p["person"] - x["person"]) < 1.0 for p in prev):
            where = np.concatenate([to_link(x["tx"], x["rx"], p["rx"]) for p in prev])
            det = [np.linalg.norm(q["rx"] - x["person"]) + np.linalg.norm(x["person"] - x["tx"]) - q["link"]
                   for q in [x] + prev]
            r["D_extra"] = np.r_[where, prev[0]["csi"], prev[1]["csi"]].astype(np.float32)
            r["E_extra"] = np.r_[where, det].astype(np.float32)
        rows.append(r)
    return rows


def fit_score(Xtr, ytr, Xte, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, early_stopping=True,
                                         validation_fraction=0.15, random_state=seed)
    clf.fit(Xtr, ytr)
    return clf.predict_proba(Xte)[:, 1]


def test():
    with open(STORE, "rb") as fh:
        data = pickle.load(fh)
    rows = build(data)
    rng = np.random.default_rng(0)
    res = dict(rule="slam_out/feasibility/rule.txt", samples=len(rows), results={})
    for scope, need in (("one stop", None), ("three stops", "D_extra")):
        R = [r for r in rows if need is None or need in r]
        tr = [r for r in R if r["role"] == "train"]
        te = [r for r in R if r["role"] == "test"]
        ytr, yte = np.array([r["y"] for r in tr]), np.array([r["y"] for r in te])
        hid = np.array([r["hidden"] for r in te])
        mis = np.array([r["mission"] for r in te])
        sets = {"A map": lambda r: r["A"],
                "B map + shuffled Wi-Fi": None,
                "C map + Wi-Fi": lambda r: np.r_[r["A"], r["C_csi"]],
                "C0 Wi-Fi, no map": lambda r: r["C0"]}
        if need:
            sets.update({"D map + Wi-Fi of 3 stops": lambda r: np.r_[r["A"], r["C_csi"], r["D_extra"]],
                         "E map + TRUE detours of 3 stops": lambda r: np.r_[r["A"], r["E_extra"]]})
        preds = {}
        for name, fn in sets.items():
            if fn is None:                                          # shuffle Wi-Fi rows within train / within test
                c_tr = np.stack([r["C_csi"] for r in tr])[rng.permutation(len(tr))]
                c_te = np.stack([r["C_csi"] for r in te])[rng.permutation(len(te))]
                Xtr = np.c_[np.stack([r["A"] for r in tr]), c_tr]
                Xte = np.c_[np.stack([r["A"] for r in te]), c_te]
            else:
                Xtr, Xte = np.stack([fn(r) for r in tr]), np.stack([fn(r) for r in te])
            preds[name] = (fit_score(Xtr, ytr, Xte) >= 0.5) == yte
            print(scope, name, f"all {preds[name].mean():.3f}  hidden {preds[name][hid].mean():.3f}", flush=True)
        um = np.unique(mis[hid])
        boot = [rng.choice(um, len(um)) for _ in range(1000)]

        def diff(a, b):
            vals = []
            for s in boot:
                m = np.concatenate([np.flatnonzero((mis == x) & hid) for x in s])
                vals.append(preds[a][m].mean() - preds[b][m].mean())
            return dict(diff=round(float(preds[a][hid].mean() - preds[b][hid].mean()), 4),
                        ci95=[round(float(np.quantile(vals, 0.025)), 4), round(float(np.quantile(vals, 0.975)), 4)])
        out = dict(train_stops=len(tr), test_stops=len(te), test_hidden=int(hid.sum()), test_missions=len(np.unique(mis)),
                   left_share_test=round(float(yte.mean()), 3),
                   accuracy={k: dict(all=round(float(v.mean()), 4), hidden=round(float(v[hid].mean()), 4))
                             for k, v in preds.items()},
                   differences_hidden={"C - B": diff("C map + Wi-Fi", "B map + shuffled Wi-Fi"),
                                       "C - A": diff("C map + Wi-Fi", "A map")})
        if need:
            out["differences_hidden"].update({"D - C": diff("D map + Wi-Fi of 3 stops", "C map + Wi-Fi"),
                                              "E - A": diff("E map + TRUE detours of 3 stops", "A map")})
        res["results"][scope] = out
    one, three = res["results"]["one stop"]["differences_hidden"], res["results"]["three stops"]["differences_hidden"]
    res["verdict"] = {"Wi-Fi carries side information": bool(one["C - B"]["diff"] >= 0.05 and one["C - B"]["ci95"][0] > 0),
                      "several stops add information": bool(three["D - C"]["diff"] >= 0.05 and three["D - C"]["ci95"][0] > 0),
                      "distance from several stops would help": bool(three["E - A"]["diff"] >= 0.10)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["results"], indent=1))
    print("verdict:", json.dumps(res["verdict"]))




def multistop():
    """People move between stops in these missions (median 4.5 m), so 'three stops on the same person' is tested
    two other ways: (E') true detours from this link + 2 other stop positions of the same mission (as if the person
    had stayed): the geometric best case; (R) how well one stop's Wi-Fi features predict the person's detour."""
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    with open(STORE, "rb") as fh:
        data = pickle.load(fh)
    rng = np.random.default_rng(1)
    by_m = {}
    for x in data:
        by_m.setdefault(x["mission"], []).append(x)
    rows = []
    for x in data:
        if not (x["present"] and x["clean"]):
            continue
        others = [o for o in by_m[x["mission"]] if o["stop"] != x["stop"] and np.linalg.norm(o["rx"] - x["rx"]) > 1.0]
        if len(others) < 2:
            continue
        pick = [others[i] for i in rng.choice(len(others), 2, replace=False)]
        det = lambda rx: np.linalg.norm(rx - x["person"]) + np.linalg.norm(x["person"] - x["tx"]) - np.linalg.norm(rx - x["tx"])
        where = np.concatenate([to_link(x["tx"], x["rx"], o["rx"]) for o in pick])
        rows.append(dict(role=x["role"], y=int(x["side"] > 0), hidden=x["hidden"], A=np.r_[x["link"], x["map"]],
                         E1=np.r_[det(x["rx"])], E3=np.r_[where, det(x["rx"]), [det(o["rx"]) for o in pick]],
                         csi=x["csi"], d=det(x["rx"])))
    tr = [r for r in rows if r["role"] == "train"]
    te = [r for r in rows if r["role"] == "test"]
    ytr, yte = np.array([r["y"] for r in tr]), np.array([r["y"] for r in te])
    hid = np.array([r["hidden"] for r in te])
    out = dict(train=len(tr), test=len(te), test_hidden=int(hid.sum()), side_accuracy_hidden={})
    for name, fn in (("A map", lambda r: r["A"]), ("A + true detour, 1 stop", lambda r: np.r_[r["A"], r["E1"]]),
                     ("A + true detours, 3 stops", lambda r: np.r_[r["A"], r["E3"]]),
                     ("true detours of 3 stops, no map", lambda r: r["E3"])):
        clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=0)
        clf.fit(np.stack([fn(r) for r in tr]), ytr)
        acc = (clf.predict(np.stack([fn(r) for r in te])) == yte)[hid].mean()
        out["side_accuracy_hidden"][name] = round(float(acc), 4)
        print("side:", name, round(float(acc), 3), flush=True)
    dtr, dte = np.array([r["d"] for r in tr]), np.array([r["d"] for r in te])
    out["detour_test_median_m"] = round(float(np.median(dte)), 2)
    out["detour_error_median_m"] = {"always the training median": round(float(np.median(np.abs(dte - np.median(dtr)))), 3)}
    for name, fn in (("map", lambda r: r["A"]), ("Wi-Fi features", lambda r: np.r_[r["A"][:1], r["csi"]]),
                     ("map + Wi-Fi", lambda r: np.r_[r["A"], r["csi"]])):
        reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=0)
        reg.fit(np.stack([fn(r) for r in tr]), dtr)
        err = np.abs(reg.predict(np.stack([fn(r) for r in te])) - dte)
        out["detour_error_median_m"][name] = round(float(np.median(err)), 3)
        print("detour error:", name, round(float(np.median(err)), 3), flush=True)
    Path("slam_out/feasibility/multistop.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parents[1])
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    {"features": features, "test": test, "multistop": multistop}[sys.argv[1]]()

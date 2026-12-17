"""Where to listen (Task 5, 13 Dec 2026). Rule: slam_out/listening/rule.txt. Nothing here is installed.

1. fit-detection   measured Wi-Fi detection model from the TRAINING missions: P(the frozen Wi-Fi network says
                   "someone" at the end of a <= 10 s stop | person at detour d from the Tx-robot link, w1 walls between
                   Tx and person, w2 walls between person and robot), logistic in (log1p d, w1, w2); plus the
                   empty-stop false-alarm rate. Threshold: 5% false alarms on validation empty stops.
                   -> slam_out/listening/detection_model.json
2. closed-loop     the robot starts at s1 of a spatial-feasibility room (slam_out/spatial/plan.json) with a hidden,
                   breathing person (or nobody). It may listen for 10 s or drive (0.4 m/s) to a reachable spot it has
                   already seen free. Each 10 s listen is RENDERED with Sionna at the chosen position and judged by the
                   frozen Wi-Fi network. Belief over "nobody" + every cell the LiDAR has not seen (online map only) is
                   updated with the detection model (false negatives AND false positives; repeated listens at one
                   spot are discounted, because a still person gives correlated answers). Equal mission time (60 s).
   policies        stay (keep listening at s1) | patrol (s1 -> c -> s3 -> c ...) | random reachable stop |
                   binary-zone IG (the old active-sensing assumption: caught iff detour < 1.5 m, no false alarms) |
                   measured IG (this teacher: expected information gain with the measured model, minus travel time)
   outcome         P(someone) after the mission, people detected (P >= 0.8), empty rooms falsely reported
                   (P >= 0.8), time to first P >= 0.8.

The trainable student (models/stop_policy.py) is only worth training if the measured-IG teacher beats stay and
patrol here: its inputs would be the online map, the belief and the Tx / robot positions (all known at run time).

    python simulation/robot_testing/listening_policy.py fit-detection --wifi <checkpoint>
    python simulation/robot_testing/listening_policy.py closed-loop --rooms test:0-11 --wifi <checkpoint>
"""
from __future__ import annotations

import argparse
import zlib
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from simulation import s3dis_robot_mission as sim  # noqa: E402

OUT = ROOT / "slam_out/listening"
DET = OUT / "detection_model.json"
CELL, LISTEN_S, SPEED, BUDGET_S = 0.25, 10.0, 0.4, 60.0
PRIOR_SOMEONE, REPEAT_DISCOUNT, REPORT = 0.5, 0.5, 0.8


# =========================================================================== geometry
def walls_crossed(wall, origin, res, a, b, n=40):
    """Number of separate wall pieces on the segment(s) a -> b. a [..., 2], b [..., 2] (broadcast)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = np.linspace(0.02, 0.98, n)
    pts = a[..., None, :] + (b - a)[..., None, :] * t[:, None]
    c = ((pts[..., 0] - origin[0]) / res).astype(int)
    r = ((pts[..., 1] - origin[1]) / res).astype(int)
    ok = (r >= 0) & (r < wall.shape[0]) & (c >= 0) & (c < wall.shape[1])
    v = np.zeros(ok.shape, bool)
    v[ok] = wall[r[ok], c[ok]]
    return (np.diff(v.astype(np.int8), axis=-1) == 1).sum(-1) + v[..., 0]


def detour(tx, rx, q):
    tx, rx, q = (np.asarray(x, float) for x in (tx, rx, q))
    return np.linalg.norm(q - tx, axis=-1) + np.linalg.norm(q - rx, axis=-1) - np.linalg.norm(rx - tx, axis=-1)


# =========================================================================== 1. detection model
def fit_detection(args):
    import torch
    from sklearn.linear_model import LogisticRegression

    from models import csi_presence_free as cf
    from models.tracking_common_names import TRAIN, VALIDATION
    net = cf.ReferenceFreeCSI(args.wifi)
    os.environ["KIROSHI_CSI_LAYOUT"] = net.layout
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = net.net.to(dev).eval()
    roles = {n: "train" for n in TRAIN} | {n: "val" for n in VALIDATION}
    for f in ("slam_out/multi_missions.json", "slam_out/step2_missions.json"):
        for j in json.loads((ROOT / f).read_text()):
            roles[j["name"]] = {"train": "train", "validation": "val"}.get(j["role"], "test")
    rows = []
    for name, role in sorted(roles.items()):
        path = ROOT / "datasets/robot_rx" / f"{name}.npz"
        if role == "test" or not path.is_file():
            continue
        z = np.load(path)
        if "n_people" in z.files and int(z["n_people"]) != 1:
            continue
        tx = z["tx"][:2]
        lens = z["sense_len"] if "sense_len" in z.files else np.full(len(z["sense_csi"]), z["sense_csi"].shape[1])
        for s in range(len(z["sense_csi"])):
            n = min(int(lens[s]), 1000)
            pres = z["sense_human_present"][s][:n]
            if n < 400 or (pres != pres[-1]).any():
                continue
            w = z["sense_csi"][s][:n]
            ends = list(range(400, n + 1, 50))
            b, sp = cf.preprocess_batch(np.stack([w[e - 400:e] for e in ends]))
            with torch.no_grad():
                p = float(torch.sigmoid(model(torch.from_numpy(b).to(dev), torch.from_numpy(sp).to(dev))[0]).mean())
            rx = z["stop_patrol_pose"][s][:2]
            row = dict(role=role, p=p, present=bool(pres[-1]))
            if pres[-1]:
                q = z["sense_human_xy"][s][n - 1]
                res, origin = float(z["res"]), np.asarray(z["origin"], float)
                row.update(d=float(detour(tx, rx, q)), w1=int(walls_crossed(z["wall"], origin, res, tx, q)),
                           w2=int(walls_crossed(z["wall"], origin, res, q, rx)))
            rows.append(row)
    val_empty = np.array([r["p"] for r in rows if r["role"] == "val" and not r["present"]])
    th = float(np.quantile(val_empty, 0.95))
    tr = [r for r in rows if r["role"] == "train" and r["present"]]
    X = np.array([[np.log1p(r["d"]), r["w1"], r["w2"]] for r in tr])
    y = np.array([r["p"] >= th for r in tr])
    lr = LogisticRegression(C=1.0).fit(X, y)
    va = [r for r in rows if r["role"] == "val" and r["present"]]
    Xv = np.array([[np.log1p(r["d"]), r["w1"], r["w2"]] for r in va])
    yv = np.array([r["p"] >= th for r in va])
    from sklearn.metrics import roc_auc_score
    fa_train = float(np.mean([r["p"] >= th for r in rows if r["role"] == "train" and not r["present"]]))
    out = dict(wifi=str(args.wifi), csi_layout=net.layout, threshold=th, coef=lr.coef_[0].tolist(),
               intercept=float(lr.intercept_[0]), false_alarm_val=0.05, false_alarm_train=round(fa_train, 4),
               train_stops=len(tr), val_stops=len(va), detect_rate_train=round(float(y.mean()), 4),
               auc_val=round(float(roc_auc_score(yv, lr.predict_proba(Xv)[:, 1])), 4) if len(set(yv)) > 1 else None,
               note="P(yes) = sigmoid(intercept + coef . [log1p(detour m), walls Tx-person, walls person-robot])")
    OUT.mkdir(parents=True, exist_ok=True)
    DET.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


class Detection:
    def __init__(self, path=DET, binary=False):
        self.binary = binary
        if not binary:
            d = json.loads(Path(path).read_text())
            self.coef, self.b, self.fa = np.array(d["coef"]), d["intercept"], max(0.02, d["false_alarm_val"])

    def p_yes(self, d, w1, w2):
        if self.binary:                                         # the old assumption: a perfect 1.5 m zone
            return (d < 1.5).astype(float) * 0.999 + 1e-3
        z = self.b + self.coef[0] * np.log1p(d) + self.coef[1] * w1 + self.coef[2] * w2
        return 1 / (1 + np.exp(-z))

    def false_alarm(self):
        return 1e-3 if self.binary else self.fa


# =========================================================================== 2. closed loop
class Room:
    """Online map, belief and Sionna rendering for one planned room and one scenario."""

    def __init__(self, room, tx_key, person, rays=100000, seed=0):
        from simulation.robot_testing import sionna_robot_experiment as rt
        self.rt, self.room, self.rays = rt, room, rays
        self.win = sim.load_window(room["area"], room["window"])
        self.tx = np.array(room["tx"][tx_key], float)
        self.person = None if person is None else np.array(person, float)
        self.rng = np.random.default_rng(seed)
        self.micro = sim.micro_motion(int((BUDGET_S + 60) * 100), self.rng, 0.01)
        self.t_person = 0                                          # person time (packets) advances with the mission
        self.robot_free = sim.largest_component(sim.plan_grid(self.win, 0.25))
        h, w = self.win.occ.shape
        self.H, self.W = int(h * self.win.res / CELL), int(w * self.win.res / CELL)
        ys, xs = np.mgrid[0:self.H, 0:self.W]
        self.cells = self.win.origin + (np.stack([xs, ys], -1) + 0.5) * CELL      # [H, W, 2]
        self.seen = np.zeros((self.H, self.W), bool)
        self.occ_seen = np.zeros((self.H, self.W), bool)
        self._scene()

    def _scene(self):
        rt = self.rt
        self._tmp = TemporaryDirectory(prefix="listen_", dir="D:/kiroshi_cache")
        walls, furn = sim.scene_boxes(self.win)
        self.scene, movers = sim.build_scene(rt, Path(self._tmp.name), self.win, walls, furn, with_human=1,
                                             wall_material=self.room["wall_material"])
        self.scene.add(rt.Transmitter(name="tx", position=[float(self.tx[0]), float(self.tx[1]), sim.TX_HEIGHT]))
        self.rx = rt.Receiver(name="rx", position=[0.0, 0.0, sim.RX_HEIGHT])
        self.scene.add(self.rx)
        self.body, self.zb = movers[sim.human_names(1)[0]]
        self.robot, self.zr = movers["robot"]
        self.solver = rt.PathSolver(deterministic=True)
        self.freqs = rt.subcarrier_frequencies(sim.SUBCARRIERS, sim.SPACING_HZ)

    def close(self):
        self._tmp.cleanup()

    def scan(self, xy, heading=0.0):
        """One simulated LiDAR scan from xy into the online map (seen free / seen occupied cells)."""
        ang, dist = sim.lidar_scan(self.win, (xy[0], xy[1], heading), self.person, rng=self.rng)
        rays = heading + np.radians(360.0 - ang)
        r = dist / 1000.0
        for a, rr in zip(rays, r):
            t = np.arange(0.1, rr, CELL * 0.5)
            p = xy[None] + t[:, None] * np.array([np.cos(a), np.sin(a)])[None]
            c, ro = ((p[:, 0] - self.win.origin[0]) / CELL).astype(int), ((p[:, 1] - self.win.origin[1]) / CELL).astype(int)
            ok = (ro >= 0) & (ro < self.H) & (c >= 0) & (c < self.W)
            self.seen[ro[ok], c[ok]] = True
            if rr < 11.9:
                e = xy + rr * np.array([np.cos(a), np.sin(a)])
                ec, er = int((e[0] - self.win.origin[0]) / CELL), int((e[1] - self.win.origin[1]) / CELL)
                if 0 <= er < self.H and 0 <= ec < self.W:
                    self.occ_seen[er, ec] = True

    def listen(self, xy, net, dev):
        """Render 10 s at xy; the frozen Wi-Fi network's mean P(person) over its 4 s windows."""
        import torch

        from models import csi_presence_free as cf
        self.robot.position = [float(xy[0]), float(xy[1]), self.zr]
        self.rx.position = [float(xy[0]), float(xy[1]), sim.RX_HEIGHT]
        amp = np.zeros((1000, 52), np.float32)
        far = self.win.origin + self.win.size / 2 + np.array([sim.AWAY, 0.0])
        for j in range(0, 1000, 50):
            if self.person is None:
                self.body.position, self.body.velocity = [float(far[0]), float(far[1]), self.zb], [0.0, 0.0, 0.0]
            else:
                k = self.t_person + j
                h = self.person + self.micro[k]
                v = (self.micro[k + 10] - self.micro[k]) / 0.1
                self.body.position = [float(h[0]), float(h[1]), self.zb]
                self.body.velocity = [float(v[0]), float(v[1]), 0.0]
            paths = self.solver(scene=self.scene, max_depth=5, samples_per_src=self.rays, los=True,
                                specular_reflection=True, diffuse_reflection=False, refraction=True, seed=1)
            amp[j:j + 50] = np.abs(paths.cfr(frequencies=self.freqs, sampling_frequency=100, num_time_steps=50,
                                             out_type="numpy")[0, 0, 0, 0])
        amp = np.abs(amp + self.rng.normal(0, 0.02 * float(amp.mean()), amp.shape))
        self.t_person += 1000
        ends = list(range(400, 1001, 50))
        b, s = cf.preprocess_batch(np.stack([amp[e - 400:e] for e in ends]))
        with torch.no_grad():
            p = torch.sigmoid(net(torch.from_numpy(b).to(dev), torch.from_numpy(s).to(dev))[0]).mean()
        return float(p)

    def drive(self, path):
        """Drive along path (list of xy): scans every 0.5 m; the person's time advances."""
        prev = path[0]
        for q in path[1:]:
            seg = np.linalg.norm(q - prev)
            for t in np.arange(0.5, seg + 1e-6, 0.5):
                self.scan(prev + (q - prev) * min(1.0, t / max(seg, 1e-6)))
            self.t_person += int(seg / SPEED * 100)
            prev = q


def reachable(room_obj, start, max_m=4.0):
    """Robot-grid cells reachable from start through cells the LiDAR has SEEN free (online map), with path length."""
    win = room_obj.win
    free = room_obj.robot_free.copy()
    rr, cc = np.nonzero(free)
    xy = sim.cell_xy(win, np.c_[rr, cc])
    sc = ((xy[:, 0] - win.origin[0]) / CELL).astype(int), ((xy[:, 1] - win.origin[1]) / CELL).astype(int)
    ok = (sc[1] >= 0) & (sc[1] < room_obj.H) & (sc[0] >= 0) & (sc[0] < room_obj.W)
    seen = np.zeros(len(xy), bool)
    seen[ok] = room_obj.seen[sc[1][ok], sc[0][ok]] & ~room_obj.occ_seen[sc[1][ok], sc[0][ok]]
    free[rr[~seen], cc[~seen]] = False
    s = sim.xy_cell(win, start)
    if not (0 <= s[0] < free.shape[0] and 0 <= s[1] < free.shape[1]):
        return {}
    free[s] = True
    import heapq
    dist = {s: 0.0}
    heap = [(0.0, s)]
    while heap:
        d, cur = heapq.heappop(heap)
        if d > dist.get(cur, np.inf) or d > max_m / sim.PLAN_RES:
            continue
        for dr, dc, w in ((1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1), (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)):
            n = (cur[0] + dr, cur[1] + dc)
            if 0 <= n[0] < free.shape[0] and 0 <= n[1] < free.shape[1] and free[n] and d + w < dist.get(n, np.inf):
                dist[n] = d + w
                heapq.heappush(heap, (d + w, n))
    return {k: v * sim.PLAN_RES for k, v in dist.items()}


class Belief:
    """P(nobody) + P(person in cell) over cells the LiDAR has not seen (a still person in a seen cell would show)."""

    def __init__(self, room_obj):
        self.r = room_obj
        self.p0 = 1 - PRIOR_SOMEONE
        self.log_like = np.zeros((room_obj.H, room_obj.W))
        self.ll0 = 0.0
        self.listens = []

    def support(self):
        return ~self.r.seen & ~self.r.occ_seen

    def post(self):
        sup = self.support()
        n = max(1, sup.sum())
        lw = np.where(sup, np.log(PRIOR_SOMEONE / n) + self.log_like, -np.inf)
        l0 = np.log(self.p0) + self.ll0
        m = max(lw.max(), l0)
        w, w0 = np.exp(lw - m), np.exp(l0 - m)
        z = w.sum() + w0
        return w / z, w0 / z

    def p_someone(self):
        return 1 - self.post()[1]

    def likelihood(self, xy, model, walls):
        d = detour(self.r.tx, xy, self.r.cells)
        w1 = walls_crossed(walls, self.r.win.origin, CELL, self.r.tx, self.r.cells, n=24)
        w2 = walls_crossed(walls, self.r.win.origin, CELL, self.r.cells, xy, n=24)
        return model.p_yes(d, w1, w2), model.false_alarm()

    def update(self, xy, yes, model):
        walls = self.r.occ_seen                                   # estimated walls: what the LiDAR saw occupied
        py, fa = self.likelihood(xy, model, walls)
        k = sum(np.linalg.norm(np.asarray(q) - xy) < 0.5 for q in self.listens)
        wgt = REPEAT_DISCOUNT ** k                                # correlated repeats count less
        self.log_like += wgt * np.log(np.where(yes, py, 1 - py) + 1e-9)
        self.ll0 += wgt * np.log((fa if yes else 1 - fa) + 1e-9)
        self.listens.append(np.asarray(xy, float))

    def info_gain(self, xy, model):
        pc, p0 = self.post()
        py, fa = self.likelihood(xy, model, self.r.occ_seen)
        k = sum(np.linalg.norm(np.asarray(q) - xy) < 0.5 for q in self.listens)
        wgt = REPEAT_DISCOUNT ** k

        def H(p, q0):
            v = np.r_[p.ravel(), q0]
            v = v[v > 0]
            return -(v * np.log2(v)).sum()
        h0 = H(pc, p0)
        p_yes = (pc * py).sum() + p0 * fa
        out = 0.0
        for yes, pr in ((True, p_yes), (False, 1 - p_yes)):
            lc = pc * np.where(yes, py, 1 - py) ** wgt
            l0 = p0 * (fa if yes else 1 - fa) ** wgt
            z = lc.sum() + l0
            out += pr * H(lc / z, l0 / z)
        return h0 - out


POLICIES = ("stay", "patrol", "random", "binary-zone IG", "measured IG")


def choose(policy, r, belief, here, step, rng, model_bin, model_meas, travel_cost):
    stops = [np.array(s) for s in r.room["stops"]]
    if policy == "stay":
        return here, [here]
    if policy == "patrol":
        order = [0, 1, 2, 1]
        q = stops[order[(step + 1) % 4]]
        return q, [here, q]
    reach = reachable(r, here)
    if not reach:
        return here, [here]
    keys = list(reach)
    xy = sim.cell_xy(r.win, np.array(keys))
    dist = np.array([reach[k] for k in keys])
    if policy == "random":
        i = int(rng.integers(len(keys)))
        return xy[i], [here, xy[i]]
    model = model_bin if policy == "binary-zone IG" else model_meas
    pick = rng.permutation(len(keys))[:60]                       # candidate stops (plus staying)
    best, best_q = -np.inf, here
    for i in list(pick) + [None]:
        q = here if i is None else xy[i]
        d = 0.0 if i is None else dist[i]
        val = belief.info_gain(q, model) - travel_cost * d / SPEED
        if val > best:
            best, best_q = val, q
    return best_q, [here, best_q]


def mission(room, tx_key, person, policy, net, dev, model_bin, model_meas, travel_cost, seed, rays):
    r = Room(room, tx_key, person, rays=rays, seed=seed)
    rng = np.random.default_rng(seed + 7)
    here = np.array(room["stops"][0], float)
    r.scan(here)
    belief = Belief(r)
    t, step, first = 0.0, 0, None
    trace = []
    try:
        while t + LISTEN_S <= BUDGET_S + 1e-6:
            p = r.listen(here, net, dev)
            t += LISTEN_S
            yes = p >= model_meas_threshold[0]
            belief.update(here, yes, model_bin if policy == "binary-zone IG" else model_meas)
            ps = belief.p_someone()
            trace.append(dict(t=t, xy=[round(float(v), 2) for v in here], p_wifi=round(p, 3), yes=bool(yes),
                              p_someone=round(float(ps), 3)))
            if first is None and ps >= REPORT:
                first = t
            q, path = choose(policy, r, belief, here, step, rng, model_bin, model_meas, travel_cost)
            move = float(np.linalg.norm(q - here))
            if move > 0.05:
                t += move / SPEED
                r.drive([here, q])
            here = np.asarray(q, float)
            step += 1
    finally:
        r.close()
    return dict(policy=policy, final_p=trace[-1]["p_someone"] if trace else None, first_report_s=first,
                listens=len(trace), trace=trace)


model_meas_threshold = [0.5]


def closed_loop(args):
    import torch

    from models import csi_presence_free as cf
    rooms = json.loads((ROOT / "slam_out/spatial/plan.json").read_text())
    role, rg = args.rooms.split(":")
    a, b = (int(x) for x in rg.split("-"))
    net = cf.ReferenceFreeCSI(args.wifi)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = net.net.to(dev).eval()
    meas = Detection()
    model_meas_threshold[0] = json.loads(DET.read_text())["threshold"]
    binz = Detection(binary=True)
    out_path = OUT / f"closed_loop_{role}_{a}-{b}{args.tag}.jsonl"
    done = set()
    if out_path.is_file():
        done = {(d["room"], d["scenario"], d["policy"]) for d in map(json.loads, out_path.read_text().splitlines())}
    policies = args.policies.split(",") if args.policies else POLICIES
    t0 = perf_counter()
    for room in rooms[role][a:b + 1]:
        scen = [("person, Tx robot side", "robot_side", room["pL"]),
                ("person realistic, Tx person side", "human_side", room["realistic"][REALISTIC_IDX]),
                ("empty", "robot_side", None)]
        for sname, tk, person in scen:
            for pol in policies:
                if (room["name"], sname, pol) in done:
                    continue
                res = mission(room, tk, person, pol, model, dev, binz, meas, args.travel_cost,
                              seed=zlib.crc32(f"{room['name']}|{sname}".encode()), rays=args.rays)
                res.update(room=room["name"], scenario=sname, person=person is not None)
                with open(out_path, "a") as f:
                    f.write(json.dumps(res) + "\n")
                print(room["name"], sname, pol, "final", res["final_p"], "first", res["first_report_s"],
                      f"({perf_counter() - t0:.0f}s)", flush=True)
    summarise(out_path)


REALISTIC_IDX = 2                                          # the first realistic position planned for the person-side Tx


def summarise(path):
    rows = [json.loads(x) for x in Path(path).read_text().splitlines()]
    out = {}
    for pol in POLICIES:
        r = [x for x in rows if x["policy"] == pol]
        if not r:
            continue
        per = [x for x in r if x["person"]]
        emp = [x for x in r if not x["person"]]
        out[pol] = dict(missions=len(r),
                        people_detected=round(float(np.mean([x["final_p"] >= REPORT for x in per])), 3) if per else None,
                        mean_p_someone_people=round(float(np.mean([x["final_p"] for x in per])), 3) if per else None,
                        empty_false_report=round(float(np.mean([x["final_p"] >= REPORT for x in emp])), 3) if emp else None,
                        mean_first_report_s=round(float(np.mean([x["first_report_s"] for x in per if x["first_report_s"]])), 1)
                        if any(x["first_report_s"] for x in per) else None)
    Path(str(path).replace(".jsonl", "_summary.json")).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def main():
    global BUDGET_S                                   # declared before its first use below (13 Dec fix)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("fit-detection", "closed-loop", "summarise"))
    ap.add_argument("--wifi", type=Path, default=ROOT / "slam_out/csi_presence_free_v4.pt")
    ap.add_argument("--rooms", default="test:0-11")
    ap.add_argument("--policies", default="")
    ap.add_argument("--travel-cost", type=float, default=0.01, help="bits per second of driving")
    ap.add_argument("--rays", type=int, default=100000)
    ap.add_argument("--file", type=Path)
    ap.add_argument("--tag", default="")
    ap.add_argument("--budget", type=float, default=BUDGET_S)
    args = ap.parse_args()
    os.chdir(ROOT)
    BUDGET_S = args.budget
    if args.mode == "fit-detection":
        fit_detection(args)
    elif args.mode == "closed-loop":
        closed_loop(args)
    else:
        summarise(args.file)


if __name__ == "__main__":
    main()

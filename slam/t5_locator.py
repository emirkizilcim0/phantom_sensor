"""Transfer 05 temporal Wi-Fi locator for the drivable simulator (opt-in: robot_rx_pygame.py --t5-locator).
EXPERIMENTAL: see slam_out/v6_next/transfer_05 for its test result. One hidden person assumed.

Inputs (all causal, robot's own estimates only): packet magnitudes streamed while the robot stands still,
SLAM robot pose/heading at each listen, SLAM-registered LiDAR returns of every scan, the known Tx position.
Never: ground truth, the empty trace, the floor plan, the person's walk.

A listen = the first 1,000 packets (10 s at 100 Hz) of one stop; shorter stops are discarded (reported).
Up to the last 5 listens form a sequence; the frame is the first listen's SLAM pose (x = heading, y = left),
as in training. A gap of more than 30 s since the previous listen starts a new sequence (stale history).
Output: the three proposals (map frame), learned probabilities incl. 'none of the three', the Wi-Fi first
choice, the map-only first choice, the listen count and the age of the estimate."""
from __future__ import annotations

import json
import sys
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "simulation", ROOT / "simulation/robot_testing", ROOT / "simulation/v6next"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

G, CELL, GX0, GY0 = 96, 0.15, -5.2, -7.2
SHIFT = np.array([2.0, 0.0])
LISTEN = 1000
MAX_GAP_S = 30.0
MAX_LISTENS = 5


class T5Locator:
    def __init__(self, tx_xy, device="cpu"):
        import torch
        import t5_model as TM
        from t5_features import amplitude_features
        from t4_floor import Screen, S

        self.torch, self.TM, self.feat, self.S = torch, TM, amplitude_features, S
        self.sel = json.loads((TM.OUT / "selection.json").read_text())
        self.nets = TM.load_nets(self.sel["tags"]["temporal"], device)
        self.trust = TM.Trust()
        self.trust.load_state_dict(torch.load(TM.CK / "trust.pt", weights_only=True, map_location="cpu")["state"])
        self.trust.eval()
        self.gain = self.sel["gains"]["temporal"]["experimental"]
        self.mode = self.sel["primary"]
        self.screen = Screen()
        self.floor_w = json.loads((ROOT / "slam_out/v6_next/transfer_04/floor_selection.json").read_text())["weight"]
        self.tx = np.asarray(tx_xy, float)[:2]
        self.scans = deque(maxlen=3000)                      # (robot_xy, returns [n, 2]) in the map frame
        self.obs = []                                        # dict(x[34], xy, heading, t_start, t_end)
        self.cur = None
        self.result, self.message = None, "waiting for a 10 s listen"
        self.mu = self.nets[0].mu.numpy(); self.sd = self.nets[0].sd.numpy()

    # ---------------------------------------------------------------- inputs
    def scan(self, robot_xy, returns_xy):
        self.scans.append((np.asarray(robot_xy, float).copy(), np.asarray(returns_xy, float).reshape(-1, 2).copy()))

    def listen_start(self, stop_id, t, robot_xy, heading):
        self.cur = dict(id=stop_id, t0=float(t), xy=np.asarray(robot_xy, float).copy(), heading=float(heading), buf=[], n=0)

    def segment(self, stop_id, seg):
        c = self.cur
        if c is None or c["id"] != stop_id or c["n"] >= LISTEN:
            return
        a = np.asarray(seg, np.float32)
        if a.ndim != 2 or a.shape[1] != 52 or not np.isfinite(a).all() or (a < 0).any():
            self.message = f"incompatible CSI segment {a.shape}: ignored"
            self.cur = None
            return
        c["buf"].append(a); c["n"] += len(a)
        if c["n"] >= LISTEN:
            self._complete()

    def listen_stop(self):
        if self.cur is not None and self.cur["n"] < LISTEN:
            self.message = f"last stop too short ({self.cur['n']} of {LISTEN} packets): not used"
        self.cur = None

    # ---------------------------------------------------------------- processing
    def _complete(self):
        c = self.cur
        self.cur = None
        a = np.concatenate(c["buf"])[:LISTEN]
        x = self.feat(a[None])[0].numpy()
        t_end = c["t0"] + LISTEN / 100.0
        if self.obs and c["t0"] - self.obs[-1]["t_end"] > MAX_GAP_S:
            self.obs = []
            self.message = "more than 30 s since the last listen: new sequence"
        self.obs.append(dict(x=x, xy=c["xy"], heading=c["heading"], t_start=c["t0"], t_end=t_end,
                             z=float(np.abs((x - self.mu) / self.sd).mean())))
        self.obs = self.obs[-MAX_LISTENS:]
        self.result = self._predict()
        self.result["t"] = t_end
        if not self.message.startswith("more than 30 s"):
            self.message = f"estimate from {len(self.obs)} listen(s)"

    def frame(self):
        o, h = self.obs[0]["xy"], self.obs[0]["heading"]
        u, v = np.array([np.cos(h), np.sin(h)]), np.array([-np.sin(h), np.cos(h)])
        to = lambda p: np.stack([(np.asarray(p) - o) @ u, (np.asarray(p) - o) @ v], -1)
        back = lambda q: o + np.asarray(q)[..., :1] * u + np.asarray(q)[..., 1:2] * v
        return to, back

    def online_map(self, to):
        """Causal occupancy (occupied, free, unknown) in the sequence frame from SLAM scans (t2_plan.causal_maps rule)."""
        free = np.zeros((G, G), np.int32); hit = np.zeros((G, G), np.int32)
        steps = np.arange(0.12, 12.0, CELL * 0.5)

        def add(arr, q):
            i = np.floor((q[:, 1] - GY0) / CELL).astype(int); j = np.floor((q[:, 0] - GX0) / CELL).astype(int)
            k = (i >= 0) & (i < G) & (j >= 0) & (j < G)
            np.add.at(arr, (i[k], j[k]), 1)
        for r, P in self.scans:
            if not len(P):
                continue
            d = P - r; rng = np.linalg.norm(d, axis=1); u = d / np.maximum(rng[:, None], 1e-9)
            m = steps[:, None] < rng[None]
            pts = r[None, None] + steps[:, None, None] * u[None]
            add(free, to(pts[m])); add(hit, to(P[rng < 11.9]))
        occ = (hit >= 1) & (hit * 3 >= free); fr = (free > 0) & ~occ
        return np.stack([occ, fr]).astype(np.uint8)

    def _predict(self):
        torch, TM = self.torch, self.TM
        to, back = self.frame()
        k = len(self.obs)
        st = to(np.array([o["xy"] for o in self.obs])) - SHIFT
        tx = to(self.tx) - SHIFT
        m = self.online_map(to)
        cm, dd = self.S.center(m, st[min(k - 1, 2), 0])
        with torch.no_grad():
            a, g = self.screen.encode(torch.tensor(cm[None]).float())
            p, z = self.screen.candidates(a, g, self.floor_w)
        props = p[0].numpy() + dd
        prior = z[0].numpy()
        pad = lambda arr: np.concatenate([arr, np.repeat(arr[-1:], 5 - len(arr), 0)]) if len(arr) < 5 else arr
        x = pad(np.stack([o["x"] for o in self.obs]))
        t = pad(np.array([o["t_end"] - self.obs[0]["t_start"] for o in self.obs]))
        d = dict(natural=x[None].astype(np.float32), st=pad(st)[None].astype(np.float32), tx=tx[None].astype(np.float32),
                 t=t[None].astype(np.float32), props=np.repeat(props[None, None], 5, 1).astype(np.float32),
                 prior=np.repeat(prior[None, None], 5, 1).astype(np.float32))
        s = TM.score(self.nets, d, "natural", "cpu")
        if self.mode == "trust":
            with torch.no_grad():
                lg, gg = self.trust(*(torch.as_tensor(d[n]) for n in ("natural",)), torch.as_tensor(s), torch.as_tensor(d["prior"]), torch.as_tensor(d["t"]))
            lg, gain = lg[0, k - 1].numpy(), float(gg[0, k - 1])
        else:
            lg, gain = np.r_[prior + self.gain * s[0, k - 1], -np.inf], self.gain
        pr = np.exp(lg - lg.max()); pr /= pr.sum()
        world = back(props + SHIFT)
        return dict(listens=k, proposals=world, prob=pr[:3], p_none=float(pr[3]), first=world[int(np.argmax(lg[:3]))],
                    map_first=world[int(np.argmax(prior))], radio=s[0, k - 1], gain=gain, mode=self.mode,
                    domain_z=float(np.mean([o["z"] for o in self.obs])))

    def view(self, now):
        if self.result is None:
            return dict(state="waiting", message=self.message, listening=None if self.cur is None else self.cur["n"])
        return dict(state="estimate", age=float(now - self.result["t"]), message=self.message,
                    listening=None if self.cur is None else self.cur["n"], **self.result)

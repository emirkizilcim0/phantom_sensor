"""transfer_02 data, multi-hypothesis model and simulation (GPU). Body: H4-PO parts (B2 failed G2, protocol rule).
Model frame = mission frame shifted by -2.0 m in x (grid centred: x' in [-7.2, 7.2])."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation"), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
import gpub_lib as L  # noqa: E402
import model_v6 as M  # noqa: E402
from e20_lab import dyn  # noqa: E402
import t2_plan as T2  # noqa: E402

SHIFT = np.array([2.0, 0.0])
MODES = ("B", "BS", "L", "S")
PATHS = T2.CACHE / "paths"


def room_bank(rn, route):
    R = json.loads((T2.OUT / "manifest.json").read_text())["rooms"][rn]
    z = lambda n: dict(np.load(PATHS / f"{n}.npz"))
    stops = R["routes"][route]["stops"]
    T = z(f"T_{rn}_c")
    Q = len(R["positions"])
    inc = np.stack([L._rows(T[f"inc/{q}"]) for q in range(Q)])
    outs, emp = [], []
    for s in stops:
        S_ = z(f"S_{rn}_{s}")
        E_ = T if s == "c" else z(f"E_{rn}_{s}")
        outs.append(np.stack([L._rows(S_[f"out/{q}"]) for q in range(Q)]))
        emp.append(L.D.empty_cfr(E_["txrx"]))
    maps = np.load(T2.CACHE / f"maps_{rn}.npz")[route]
    win = np.array([[w["k0"], w["k1"]] for w in R["routes"][route]["windows"]])
    return dict(room=rn, inc=inc, out=np.stack(outs), empty=np.stack(emp), maps=maps,
                stops=np.array([R["stops"][s] for s in stops]) - SHIFT, tx=np.array(R["tx"]) - SHIFT,
                t_end=win[:, 1] / 100.0, windows=win, positions=np.array(R["positions"]) - SHIFT,
                pos_world=np.array(R["positions_world"]), yaw0=0.0, n_stops=len(stops), design=route, part=R["part"], building=R["area"])


class Sim:
    def __init__(self, bank, dev="cuda"):
        self.b, self.dev = bank, dev
        self.body = L.Body(dev)
        self.freq = torch.as_tensor(L.D.F_ABS, device=dev)
        self.n = int(bank.win[:, :, 1].max().item()) // 10 + 3

    def clean(self, ri, q, yaw, delta):
        b = self.b
        ref = torch.cat((b.posw[ri, q], torch.full((len(q), 1), 1.10, device=self.dev, dtype=torch.float64)), 1)
        inc = b.inc[ri, q]
        coef = lambda a: ((a[..., 0] + 1j * a[..., 1])[..., None] * torch.exp(-2j * math.pi * self.freq * a[..., 2:3])).to(torch.complex64)
        ci = coef(inc)
        parts = []
        for s in range(L.SMAX):
            out = b.out[ri, s, q]
            ki, kj = inc[..., 3:6], -out[..., 3:6]
            mat = self.body.S(ki, kj, inc[..., 2] * L.D.C0, out[..., 2] * L.D.C0, ref, yaw).to(torch.complex64)
            start = b.win[ri, s, 0]
            steps = (start[:, None] // 10 + torch.arange(102, device=self.dev)).clamp(max=self.n - 1)
            dl = delta.gather(1, steps[..., None].expand(-1, -1, 3)).float()
            a = torch.exp(-1j * self.body.K * torch.bmm(dl, ki.float().transpose(1, 2)))
            v = torch.exp(1j * self.body.K * torch.bmm(dl, kj.float().transpose(1, 2)))
            wave = torch.einsum("bti,bif,btif->btf", a, ci, torch.einsum("bij,btj,bjf->btif", mat, v, coef(out)))
            tick = (start % 10)[:, None] + torch.arange(1000, device=self.dev)
            base = (tick // 10)[..., None].expand(-1, -1, 52)
            parts.append(torch.lerp(wave.gather(1, base), wave.gather(1, base + 1), ((tick % 10) / 10.)[..., None].to(wave.dtype)))
        return torch.stack(parts, 1)

    @torch.no_grad()
    def simulate(self, rows, seed, variants, cue=None):
        """rows [N, 6]: room idx, q, donor, mode, yaw, snr. Returns fp16 AM1 inputs per variant."""
        t = torch.as_tensor(rows, device=self.dev)
        ri, q, donor = t[:, :3].long().T
        gen = lambda s: torch.Generator(device=self.dev).manual_seed(int(s))
        delta = L.motion([MODES[int(k)] for k in rows[:, 3]], self.n, gen(seed), len(rows), self.dev)
        peak = delta.norm(dim=-1).amax(1)
        delta = delta * (.06 / peak.clamp_min(.06))[:, None, None]
        h0 = self.b.empty[ri, :, None].expand(-1, -1, 1000, -1)
        m = self.b.mask[ri]

        def receive(body, noise=True, xy=None):
            h = h0 + body
            if xy is not None:                                  # positive control only: learnability 2-D cue
                import learn2d as LC
                ph = torch.rand(len(rows), 3, device=self.dev, generator=gen(seed + 7), dtype=torch.float64) * 2 * math.pi
                c = LC.cue(torch.stack([(xy[:, 0] + 7.2) / 14.4 * 10 - 5, (xy[:, 1] + 7.2) / 14.4 * 10 - 5], 1).double(), ph, "new", dev=self.dev)
                h = h * (1 + c[:, None]).to(h.dtype)
            hs = h.flatten(0, 1)
            if noise:
                x = L.impair(hs, gen(seed + 1), t[:, 5].repeat_interleave(L.SMAX))
            else:
                x = hs.abs().float()
            x = dyn(x.reshape(len(rows), L.SMAX, 250, 4, 52).mean(3))
            return (x * m[:, :, None, None]).half()
        y = self.clean(ri, q, t[:, 4], delta)
        out = {}
        if "x" in variants:
            out["x"] = receive(y, xy=self.b.pos[ri, q].double() if cue else None)
        if "swap" in variants:
            out["swap"] = receive(self.clean(ri, donor, t[:, 4], delta))
        if "off" in variants:
            out["off"] = receive(torch.zeros_like(y))
        if "clean" in variants:
            out["clean"] = receive(y, noise=False)
        return out


def bank_for(part, route):
    man = json.loads((T2.OUT / "manifest.json").read_text())
    rooms = [room_bank(rn, route) for rn, R in man["rooms"].items() if R["part"] == part]
    return L.Bank(rooms, "cuda"), rooms


def schedule(bank, rooms, draws, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for i, r in enumerate(rooms):
        P = r["positions"]
        d = np.linalg.norm(P[None] - P[:, None], axis=-1)
        for j in range(draws):
            for q in range(len(P)):
                far = np.flatnonzero(d[q] >= 1.0)
                rows.append([i, q, rng.choice(far) if len(far) else q, j % 4, rng.uniform(0, 2 * np.pi), rng.uniform(15, 30)])
    rows = np.array(rows, float)
    return rows[rng.permutation(len(rows))]


# ------------------------------------------------------------------------------------------------ model
class MH(nn.Module):
    """V6Loc (cell queries x stop tokens; heatmap + offset) + K learned attention-pooled hypotheses."""

    def __init__(self, use_csi=True, K=3):
        super().__init__()
        self.loc = M.V6Loc(use_csi=use_csi, grid_in=96, cell_in=0.15, grid_out=48)
        d = self.loc.d
        self.K = K
        self.att = nn.Linear(d, K)
        self.hyp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2))           # logit, log sigma
        self.cache = {}
        self.loc.logit.register_forward_hook(lambda m, i, o: self.cache.__setitem__("h", i[0]))
        self.loc.offset.register_forward_hook(lambda m, i, o: self.cache.__setitem__("off", torch.tanh(o) * self.loc.cell_out))

    def forward(self, x, geo, maps, mask):
        o = self.loc(x, geo, maps, mask)
        h, off = self.cache["h"], self.cache["off"]                                       # [B, C, d], [B, C, 2]
        a = torch.softmax(self.att(h) + o["logits"][..., None], 1)                       # [B, C, K]
        xy = torch.einsum("bck,bcj->bkj", a, o["cells"][None] + off)
        pooled = torch.einsum("bck,bcd->bkd", a, h)
        z = self.hyp(pooled)
        o.update(hyp_xy=xy, hyp_logit=z[..., 0], hyp_logsig=z[..., 1].clamp(-1.5, 1.5))
        return o


def loss_fn(o, tgt):
    ce = -(M.soft_target(tgt, cells=o["cells"]) * F.log_softmax(o["logits"], -1)).sum(-1).mean()
    sig = o["hyp_logsig"].exp()
    d2 = ((o["hyp_xy"] - tgt[:, None]) ** 2).sum(-1)
    logp = F.log_softmax(o["hyp_logit"], -1) - d2 / (2 * sig ** 2) - 2 * o["hyp_logsig"]
    nll = -torch.logsumexp(logp, -1).mean()
    return ce + 0.5 * nll, dict(ce=float(ce.detach()), nll=float(nll.detach()))


def geo_of(bank, ri):
    return torch.cat([bank.stops[ri], bank.tx[ri][:, None].expand(-1, L.SMAX, 2), torch.ones(len(ri), L.SMAX, 1, device=ri.device),
                      bank.t_end[ri][..., None] / 60.0], -1) * bank.mask[ri][..., None]

"""Transfer 08 phase 3, Phase 2: does preprocessing lose the walking spatial information? Design A (single position),
end-to-end learned encoders on raw packet amplitudes vs the describe() learner, windows 1-12 s, 3 seeds, controls.
Noise is drawn on the fly (independent per draw; RULES: 2% of the stop's noise-free empty mean); plant before noise.
    python simulation/v6next/t8p3_phase2.py [GPU|CPU] -> transfer_08_phase3/phase2.json"""
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "simulation/v6next")]
import t8p3_lib as L  # noqa: E402
import t8p2_learn as P2  # noqa: E402

DEV = "cuda" if len(sys.argv) > 1 and sys.argv[1] == "GPU" else "cpu"
WINDOWS = (100, 200, 400, 800, 1200)
SEEDS = (31, 32, 33)


def mission_arrays(rows):
    """Clean 12 s stream at s0 (t = 7..19 s), empty amplitude, target trajectory (relative to s0), Tx."""
    clean = np.stack([np.concatenate(list(r["clean"]["A"])) for r in rows]).astype("f")         # [N,1200,52]
    empty = np.stack([r["empty"]["A"][0] for r in rows]).astype("f")                              # [N,52]
    traj = np.stack([r["traj"][700:1900] for r in rows]).astype("f")                              # [N,1200,2]
    return clean, empty, traj


class Enc(nn.Module):
    def __init__(self, kind, ch=32):
        super().__init__()
        self.kind = kind
        if kind in ("raw", "diff"):
            self.f = nn.Sequential(nn.Conv1d(52, ch, 9, stride=2, padding=4), nn.SiLU(), nn.Conv1d(ch, ch, 9, stride=2, padding=4), nn.SiLU(),
                                   nn.Conv1d(ch, ch, 9, stride=2, padding=4), nn.SiLU())
        elif kind == "multires":
            self.b = nn.ModuleList([nn.Sequential(nn.Conv1d(52, ch // 2, 7, padding=3 * d, dilation=d), nn.SiLU(),
                                                  nn.Conv1d(ch // 2, ch // 2, 7, padding=3 * d, dilation=d, stride=2), nn.SiLU()) for d in (1, 4, 16)])
        elif kind == "joint":
            self.f = nn.Sequential(nn.Conv2d(1, 8, (9, 5), stride=(2, 1), padding=(4, 2)), nn.SiLU(), nn.Conv2d(8, 12, (9, 5), stride=(2, 2), padding=(4, 2)), nn.SiLU(),
                                   nn.Conv2d(12, 16, (9, 5), stride=(2, 2), padding=(4, 2)), nn.SiLU())
        self.out = 2 * (ch if kind in ("raw", "diff") else 3 * (ch // 2) if kind == "multires" else 16 * 13)

    def forward(self, x):
        """x [B,T,52] packet magnitudes -> [B,out]. Learned scale-free normalisation: per-listen mean, time-mean removed."""
        z = x / x.mean((1, 2), keepdim=True).clamp_min(1e-12)
        z = z - z.mean(1, keepdim=True)
        if self.kind == "diff":
            z = torch.diff(z, dim=1)
        if self.kind == "joint":
            h = self.f(z[:, None])                                                 # [B,16,T',13]
            return torch.cat([h.mean(2).flatten(1), h.std(2).flatten(1)], 1)
        h = torch.cat([b(z.transpose(1, 2)) for b in self.b], 1) if self.kind == "multires" else self.f(z.transpose(1, 2))
        return torch.cat([h.mean(-1), h.std(-1)], 1)


class Scorer(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.enc = Enc(kind)
        self.head = nn.Sequential(nn.Linear(self.enc.out + 7, 48), nn.SiLU(), nn.Linear(48, 1))

    def forward(self, x, tx, cand):
        e = self.enc(x)
        C = cand.shape[1]
        g = torch.cat([cand / 3, cand.norm(dim=-1, keepdim=True) / 3, (cand - tx[:, None]) / 3, (cand - tx[:, None]).norm(dim=-1, keepdim=True) / 3,
                       torch.ones_like(cand[..., :1])], -1)
        return self.head(torch.cat([e[:, None].expand(-1, C, -1), g], -1))[..., 0]


def observe(clean, empty, traj, W, gen, kind):
    """Torch (device) version. Last W packets; plant (pre-noise, distance-coded 2%) / no-person / natural; |clean + sigma Z|."""
    c = clean[:, -W:]
    if kind == "no_person":
        c = empty[:, None].expand(-1, W, -1)
    if kind == "planted":
        f = .5 + .4 * traj[:, -W:].norm(dim=-1)
        c = c * (1 + .02 * torch.sin(2 * np.pi * torch.cumsum(f, 1) / 100.))[..., None]
    sig = .02 * empty.mean(1)[:, None, None]
    return (c + sig * torch.randn(c.shape, generator=gen, device=c.device)).abs()


def run(rows, arrays, enc, W, kind):
    clean, empty, traj = (torch.tensor(a, device=DEV) for a in arrays)
    rooms = np.array([r["room"] for r in rows]); ub = np.unique(rooms)
    fold = {u: i % 4 for i, u in enumerate(np.random.default_rng(3).permutation(ub))}
    F = np.array([fold[r] for r in rooms])
    y = arrays[2][:, -1]; tx = np.stack([r["tx"] for r in rows]).astype("f")
    recs = []
    for k in range(4):
        tr, te = np.flatnonzero(F != k), np.flatnonzero(F == k)
        groups = [tr[rooms[tr] == u] for u in np.unique(rooms[tr])]
        nets = []
        for s in SEEDS:
            torch.manual_seed(s); rng = np.random.default_rng(s); gen = torch.Generator(device=DEV).manual_seed(s)
            net = Scorer(enc).to(DEV); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
            for step in range(400):
                loss = 0
                for gi in rng.choice(len(groups), 6):
                    g = groups[gi]
                    x = observe(clean[g], empty[g], traj[g], W, gen, kind)
                    if kind == "shuffled_csi":
                        x = x[torch.as_tensor(rng.permutation(len(g)), device=DEV)]
                    yy, tt = P2.rotate(rng, y[g], tx[g])
                    sc = net(x, torch.tensor(tt, dtype=torch.float32, device=DEV), torch.tensor(yy, dtype=torch.float32, device=DEV)[None].expand(len(g), -1, -1))
                    loss = loss + nn.functional.cross_entropy(sc - sc.mean(1, keepdim=True), torch.arange(len(g), device=DEV))
                opt.zero_grad(); (loss / 6).backward(); opt.step()
            nets.append(net.eval())
        for u in np.unique(rooms[te]):
            g = te[rooms[te] == u]
            for rep in range(P2.NEV):
                gen = torch.Generator(device=DEV).manual_seed(zlib.crc32(f"{u}|{rep}".encode()))
                x = observe(clean[g], empty[g], traj[g], W, gen, kind)
                if kind == "shuffled_csi":
                    x = x[torch.as_tensor(np.random.default_rng(1000 + rep).permutation(len(g)), device=DEV)]
                with torch.no_grad():
                    S = sum(n(x, torch.tensor(tx[g], device=DEV), torch.tensor(y[g], device=DEV)[None].expand(len(g), -1, -1)) for n in nets).cpu().numpy()
                for a in range(len(g)):
                    for b in range(a + 1, len(g)):
                        if np.linalg.norm(y[g[a]] - y[g[b]]) < 1:
                            continue
                        dd = S[a, a] + S[b, b] - S[a, b] - S[b, a]
                        recs.append((u, g[a], g[b], 1. if dd > 1e-9 else .5 if abs(dd) <= 1e-9 else 0., False, rep))
    return L.summarise(recs)


def main():
    torch.set_num_threads(4)
    rows = P2.build("walk12"); arrays = mission_arrays(rows)
    stage = sys.argv[2] if len(sys.argv) > 2 else "small"
    cfg = [(e, W) for e in ("raw", "multires", "joint") for W in (400, 1200)] if stage == "small" else           [(e, W) for e in ("raw", "multires", "joint", "diff") for W in WINDOWS]
    kinds = ("natural", "planted", "shuffled_csi")
    import gpu_budget as gb
    gb.LEDGER, gb.HEART = L.OUT / "gpu.jsonl", L.OUT / ".heartbeat.json"; gb.CAP_S, gb.PHASE_CAP_S = 1800., None
    res = {}; dst = L.OUT / f"phase2_{stage}.json"
    if dst.exists():
        res = json.loads(dst.read_text())
    with gb.Budget(f"T8p3 phase2 {stage} ({DEV})", 900) as b:
        b.watchdog()
        for enc, W in cfg:
            for kind in kinds:
                key = f"{enc}_{W}_{kind}"
                if key in res:
                    continue
                b.check(60); t0 = time.time()
                res[key] = run(rows, arrays, enc, W, kind)
                res[key]["seconds"] = time.time() - t0
                v = res[key]; print(enc, W, kind, round(v["mean"], 3), [round(c, 3) for c in v["ci"]], round(v["seconds"]), flush=True)
                dst.write_text(json.dumps(res, indent=1, default=float))            # resumable
            res[f"{enc}_{W}_natural_minus_shuffled"] = L.diff(res[f"{enc}_{W}_natural"], res[f"{enc}_{W}_shuffled_csi"])
            n = Scorer(enc).eval(); x = torch.rand(1, W, 52); t1 = time.time()
            with torch.no_grad():
                for _ in range(20):
                    n(x, torch.zeros(1, 2), torch.zeros(1, 3, 2))
            res[f"{enc}_{W}_latency"] = dict(cpu_inference_ms=(time.time() - t1) / 20 * 1000, params=sum(p.numel() for p in n.parameters()))
            dst.write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()

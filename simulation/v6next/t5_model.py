"""Transfer 05: temporal Wi-Fi ranker (causal GRU + gap-aware attention over listens), last-listen ranker,
learned trust fusion. Inputs: amplitude descriptors, stop poses, Tx, listen end times, causal proposals.
No geometric teacher: supervision = candidate hits within 2 m of the CURRENT position + within-room site matching."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation"), str(ROOT / "simulation/v6next")]
BASE = ROOT / "slam_out/v6_next"
OUT = BASE / "transfer_05"
RUN = OUT / "run"
CK = OUT / "checkpoints"
SHIFT = np.array([2.0, 0.0])
NF = 34


def positions(name):
    for d in ("transfer_05", "transfer_04"):
        rr = json.loads((BASE / d / "rooms.json").read_text())
        if name in rr:
            return np.asarray(rr[name]["positions"]) - SHIFT, rr[name]["area"]
    keep = json.loads((BASE / "transfer_03/audit_02.json").read_text())[name]["keep"]
    r = json.loads((BASE / "transfer_02/manifest.json").read_text())["rooms"][name]
    return np.asarray(r["positions"])[keep] - SHIFT, r.get("area", name)


def load(part, variants=("natural",)):
    M = dict(np.load(RUN / f"missions_{part}.npz"))
    P = dict(np.load(RUN / f"props_{part}.npz"))
    S = np.load(RUN / f"signals_{part}.npz")
    assert list(P["names"]) == list(M["names"])
    pos = [positions(n) for n in M["names"]]
    r = M["room"]
    y = np.stack([pos[i][0][q] for i, q in zip(r, M["q"])])            # [N, 5, 2] current site per stop
    d = dict(room=r, mode=M["mode"], kind=M["kind"], q=M["q"], donor=M["donor"], y=y.astype(np.float32),
             st=P["stops"][r].astype(np.float32), tx=P["tx"][r].astype(np.float32), t=P["t_end"][r].astype(np.float32),
             props=P["props"][r].astype(np.float32), prior=P["prior"][r].astype(np.float32),
             building=np.array([pos[i][1] for i in r]), names=M["names"], speed=M["speed"], path_len=M["path_len"])
    for v in variants:
        d[v] = S[v].astype(np.float32)
    d["hits"] = (np.linalg.norm(d["props"] - y[:, :, None], axis=-1) < 2.0)
    return d


class Temporal(nn.Module):
    def __init__(self, last=False, d=12, h=32):
        super().__init__()
        self.last = last
        self.register_buffer("mu", torch.zeros(NF)); self.register_buffer("sd", torch.ones(NF))
        self.embed = nn.Sequential(nn.Linear(NF, 32), nn.SiLU(), nn.Linear(32, d))
        self.tok = nn.Sequential(nn.Linear(d + 6, h), nn.SiLU())
        self.gru = nn.GRU(h, h, batch_first=True)
        self.loc = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, d))
        self.att = nn.Sequential(nn.Linear(h + d + 2, 16), nn.SiLU(), nn.Linear(16, 1))
        self.cur = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, h))
        self.wh = nn.Linear(h, h, bias=False)

    def forward(self, x, st, tx, t, cand):
        """x [B,5,34] st [B,5,2] tx [B,2] t [B,5] cand [B,5,C,2] (candidates for the position AT listen k) -> [B,5,C]."""
        B = len(x)
        nx = ((x - self.mu) / self.sd).clamp(-7, 7)
        z = self.embed(nx) - self.embed(torch.zeros_like(nx))                      # [B,5,d]
        gap = torch.cat([torch.zeros_like(t[:, :1]), t.diff(dim=1)], 1)
        tok = self.tok(torch.cat([z, st / 3., tx[:, None].expand(-1, 5, -1) / 3., t[..., None] / 60., gap[..., None] / 10.], -1))
        H = tok if self.last else self.gru(tok)[0]                                 # [B,5,h] causal
        c = cand[:, :, :, None]                                                    # [B,5(k),C,1,2]
        rel = torch.cat([c - st[:, None, None], (c - tx[:, None, None, None]).expand(-1, -1, -1, 5, -1)], -1) / 3.
        bil = (self.loc(rel) * z[:, None, None]).sum(-1)                           # [B,k,C,j]
        dt = (t[:, :, None] - t[:, None, :]) / 10.                                 # [B,k,j]
        same = torch.eye(5, device=x.device).expand(B, -1, -1)
        a = self.att(torch.cat([H[:, :, None].expand(-1, -1, 5, -1), z[:, None].expand(-1, 5, -1, -1), dt[..., None], same[..., None]], -1))[..., 0]
        allowed = same.bool() if self.last else torch.ones(5, 5, device=x.device).tril().bool().expand(B, -1, -1)
        a = torch.softmax(a.masked_fill(~allowed, -1e9), -1)
        s = (bil * a[:, :, None]).sum(-1)
        relk = torch.cat([cand - st[:, :, None], cand - tx[:, None, None]], -1) / 3.
        s = s + (self.cur(relk) * self.wh(H)[:, :, None]).sum(-1)
        return s - s.mean(-1, keepdim=True)


def groups(d, idx=None):
    idx = np.arange(len(d["room"])) if idx is None else idx
    out = []
    for i in np.unique(d["room"][idx]):
        for m in range(4):
            j = idx[(d["room"][idx] == i) & (d["mode"][idx] == m)]
            if len(j) >= 12:
                out.append(np.resize(np.random.default_rng(int(i) * 7 + m).permutation(j), 512))
    return np.stack(out)


def T(d, keys, dev, idx=None):
    return [torch.as_tensor(d[k] if idx is None else d[k][idx], device=dev) for k in keys]


def augment(st, tx, *pts, gen, dev):
    """Random axis swap and sign flips (rigid relabelling of the planar frame; radio descriptors are frame-free)."""
    B = len(st)
    sw = torch.randint(2, (B,), device=dev, generator=gen).bool()
    sg = torch.randint(2, (B, 2), device=dev, generator=gen) * 2. - 1.
    def f(u):
        shp = (B,) + (1,) * (u.dim() - 2) + (2,)
        u = torch.where(sw.view((B,) + (1,) * (u.dim() - 1)), u.flip(-1), u)
        return u * sg.view(shp)
    return f(st), f(tx), [f(p) for p in pts]


def region_loss(s3, hit):
    """Pairwise candidate ranking on true 2 m hits (ties ignored). s3 [B,5,3], hit [B,5,3] bool."""
    w = hit.float()
    diff = w[..., :, None] - w[..., None, :]
    pred = s3[..., :, None] - s3[..., None, :]
    return (F.softplus(-diff * pred) * diff.abs()).sum() / diff.abs().sum().clamp_min(1.)


def fit(d, v, variant, seed, dev, steps=2000, last=False, tag=None, clock=None, idx=None, log=True):
    torch.manual_seed(seed); gen = torch.Generator(device=dev).manual_seed(seed)
    tag = tag or f"{'last' if last else 'temporal'}_{variant}_{seed}"
    path = CK / f"{tag}.pt"
    CK.mkdir(parents=True, exist_ok=True)
    x, y, st, tx, t, P, H = T(d, [variant, "y", "st", "tx", "t", "props", "hits"], dev)
    g = torch.as_tensor(groups(d, idx), device=dev)
    vx, vy, vst, vtx, vt, vP, vH = T(v, [variant, "y", "st", "tx", "t", "props", "hits"], dev)
    net = Temporal(last).to(dev)
    sel = x if idx is None else x[torch.as_tensor(idx, device=dev)]
    net.mu.copy_(sel.mean((0, 1))); net.sd.copy_(sel.std((0, 1)).clamp_min(1e-3))
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
    best, hist = 1e9, []
    for step in range(1, steps + 1):
        net.train()
        gi = g[torch.randint(len(g), (16, 1), device=dev, generator=gen), torch.randint(512, (16, 12), device=dev, generator=gen)]
        h = gi.flatten()
        yk = y[gi]                                                                  # [16,12,5,2]
        other = yk.permute(0, 2, 1, 3)[:, None].expand(-1, 12, -1, -1, -1).reshape(-1, 5, 12, 2)  # group members' CURRENT positions
        cand = torch.cat([P[h], other], 2)                                          # [192,5,15,2]
        s_t, x_t, (c_t,) = augment(st[h], tx[h], cand, gen=gen, dev=dev)
        z = net(x[h], s_t, x_t, t[h], c_t)                                          # [192,5,15]
        rl = region_loss(z[..., :3], H[h])
        za = z[..., 3:].view(16, 12, 5, 12)
        za = za - za.mean(1, keepdim=True)
        aux = F.cross_entropy(za.permute(0, 2, 1, 3).reshape(-1, 12), torch.arange(12, device=dev).repeat(16 * 5))
        loss = rl + .55 * aux + .003 * z.square().mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.); opt.step()
        if step == int(steps * .7):
            opt.param_groups[0]["lr"] = 5e-4
        if step % 200 == 0 or step == steps:
            if clock:
                clock.check(10)
            net.eval()
            with torch.no_grad():
                sv = score([net], v, variant, dev)
                vl = float(region_loss(torch.as_tensor(sv, device=dev), vH))
                hist.append([step, float(loss), vl])
                if vl < best:
                    best = vl; torch.save(dict(state=net.state_dict(), step=step, val=vl, last=last), path)
    (CK / f"{tag}.json").write_text(json.dumps(hist))
    if log:
        print(tag, "best", round(best, 4), "at", min(hist, key=lambda r: r[2])[0], flush=True)
    return path


def load_nets(tags, dev="cpu"):
    nets = []
    for tg in tags:
        ck = torch.load(CK / f"{tg}.pt", map_location="cpu", weights_only=True)
        n = Temporal(ck["last"]); n.load_state_dict(ck["state"]); nets.append(n.eval().to(dev))
    return nets


@torch.no_grad()
def score(nets, d, variant, dev, x=None, idx=None):
    """Mean over nets and the 8 planar symmetries of the 3-proposal scores at every prefix -> [N,5,3]."""
    xs = torch.as_tensor(d[variant] if x is None else x, device=dev)
    keys = ["st", "tx", "t", "props"]
    st, tx, t, P = T(d, keys, dev)
    if idx is not None:
        xs, st, tx, t, P = (a[torch.as_tensor(idx, device=dev)] for a in (xs, st, tx, t, P))
    out = []
    for i in range(0, len(xs), 1024):
        sl = slice(i, i + 1024); acc = 0; n = 0
        for net in nets:
            for swap in (False, True):
                for sx in (1., -1.):
                    for sy in (1., -1.):
                        f = lambda u: (u.flip(-1) if swap else u) * u.new_tensor([sx, sy])
                        acc = acc + net(xs[sl], f(st[sl]), f(tx[sl]), t[sl], f(P[sl])); n += 1
        out.append((acc / n).cpu())
    return torch.cat(out).numpy()


class Trust(nn.Module):
    """Learned reliability: per-example radio gain g(phi) >= 0 and a 'none of the three' logit."""
    def __init__(self):
        super().__init__()
        self.register_buffer("mu", torch.zeros(NF)); self.register_buffer("sd", torch.ones(NF))
        self.sig = nn.Sequential(nn.Linear(2 * NF, 32), nn.SiLU(), nn.Linear(32, 16))
        self.head = nn.Sequential(nn.Linear(16 + 5 + 11, 32), nn.SiLU(), nn.Linear(32, 2))

    def phi(self, x, s, prior, t):
        nx = ((x - self.mu) / self.sd).clamp(-7, 7)                               # [B,5,34]
        prev = torch.cat([nx[:, :1], nx[:, :-1]], 1)
        sig = self.sig(torch.cat([nx, nx - prev], -1))                             # [B,5,16]
        o = prior.argsort(-1, descending=True)
        ps, ss = prior.gather(-1, o), s.gather(-1, o)
        pr = torch.softmax(prior, -1).amax(-1, keepdim=True)
        gap = torch.cat([torch.zeros_like(t[:, :1]), t.diff(dim=1)], 1)[..., None] / 10.
        k = torch.eye(5, device=x.device).expand(len(x), -1, -1)
        return torch.cat([sig, k, ps - ps[..., :1], ss, s.std(-1, keepdim=True), pr, gap, (ss[..., :1] - ss[..., 1:2]),
                          torch.ones_like(pr)], -1)

    def forward(self, x, s, prior, t):
        o = self.head(self.phi(x, s, prior, t))
        g = F.softplus(o[..., 0])
        return torch.cat([prior + g[..., None] * s, o[..., 1:]], -1), g          # logits [B,5,4] (index 3 = none)


def trust_loss(logits, hit):
    lp = F.log_softmax(logits, -1)
    target = torch.cat([hit.float(), (~hit.any(-1, keepdim=True)).float()], -1)
    return -torch.logsumexp(lp.masked_fill(target < .5, -1e9), -1).mean()

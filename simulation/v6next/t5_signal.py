"""Transfer 05 receiver simulation for time-ordered missions (GPU). Per stop k the CORRECT incoming/outgoing
paths and world reference of that stop's actual site; one subject motion trace, one SNR per mission.
Outputs amplitude descriptors (t4_signal.feature[..., 34:]) and, for natural CSI, the full 68 (reference only).
    python simulation/v6next/t5_signal.py check     # equivalence + causality checks (small)
    python simulation/v6next/t5_signal.py PART      # train | val | test"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation"), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
import t2_lib as TL  # noqa: E402
import t3_data  # noqa: E402
import t4_signal  # noqa: E402
from t4_signal import feature, summary  # noqa: E402

OUT = ROOT / "slam_out/v6_next/transfer_05"
RUN = OUT / "run"
VARIANTS = dict(train=["natural", "plant"], val=["natural", "plant", "off"], test=["natural", "plant", "off", "swap"])
SEED = dict(train=5101, val=5202, test=5303)


def budget():
    import gpu_budget as g
    g.LEDGER, g.HEART = OUT / "gpu.jsonl", OUT / ".heartbeat.json"
    rec = [json.loads(l) for l in open(g.LEDGER)]
    ext = sum(r.get("seconds", 0) for r in rec if r["kind"] in ("end", "crash_charge") and r["tag"].startswith("T3 trace"))
    g.CAP_S, g.PHASE_CAP_S = ext + 1800.0, None               # protocol: 1,800 s on top of the recorded extraction
    return g


def rooms(part):
    if part == "test":
        return t3_data.rooms_for("new", root=OUT, manifest="rooms.json")
    return t4_signal.rooms(part)


def clean_seq(sim, ri, q, yaw, delta):
    """t2_lib.Sim.clean with a per-stop site q[:, s] and yaw[:, s]."""
    b, L = sim.b, TL.L
    coef = lambda a: ((a[..., 0] + 1j * a[..., 1])[..., None] * torch.exp(-2j * math.pi * sim.freq * a[..., 2:3])).to(torch.complex64)
    parts = []
    for s in range(L.SMAX):
        qs, ys = q[:, s], yaw[:, s]
        ref = torch.cat((b.posw[ri, qs], torch.full((len(qs), 1), 1.10, device=sim.dev, dtype=torch.float64)), 1)
        inc, out = b.inc[ri, qs], b.out[ri, s, qs]
        ki, kj = inc[..., 3:6], -out[..., 3:6]
        mat = sim.body.S(ki, kj, inc[..., 2] * L.D.C0, out[..., 2] * L.D.C0, ref, ys).to(torch.complex64)
        start = b.win[ri, s, 0]
        steps = (start[:, None] // 10 + torch.arange(102, device=sim.dev)).clamp(max=sim.n - 1)
        dl = delta.gather(1, steps[..., None].expand(-1, -1, 3)).float()
        a = torch.exp(-1j * sim.body.K * torch.bmm(dl, ki.float().transpose(1, 2)))
        v = torch.exp(1j * sim.body.K * torch.bmm(dl, kj.float().transpose(1, 2)))
        wave = torch.einsum("bti,bif,btif->btf", a, coef(inc), torch.einsum("bij,btj,bjf->btif", mat, v, coef(out)))
        tick = (start % 10)[:, None] + torch.arange(1000, device=sim.dev)
        base = (tick // 10)[..., None].expand(-1, -1, 52)
        parts.append(torch.lerp(wave.gather(1, base), wave.gather(1, base + 1), ((tick % 10) / 10.)[..., None].to(wave.dtype)))
    return torch.stack(parts, 1)


def motion(sim, modes, seed, n):
    g = torch.Generator(device=sim.dev).manual_seed(int(seed))
    d = TL.L.motion([TL.MODES[int(k)] for k in modes], sim.n, g, n, sim.dev)
    return d * (.06 / d.norm(dim=-1).amax(1).clamp_min(.06))[:, None, None]


def receive(h, snr, seed):
    g = torch.Generator(device=h.device).manual_seed(int(seed))
    iq = TL.L.impair(h.flatten(0, 1), g, snr.repeat_interleave(5), return_iq=True)
    return feature(iq)                                       # [N, 5, 68]


@torch.no_grad()
def batch(sim, M, idx, seed, variants):
    dev = sim.dev
    T = lambda a: torch.as_tensor(a, device=dev)
    ri = T(M["room"][idx]).long(); q = T(M["q"][idx]).long(); yaw = T(M["yaw"][idx]).double()
    snr = T(M["snr"][idx]).double()
    delta = motion(sim, M["mode"][idx], seed, len(idx))
    h0 = sim.b.empty[ri, :, None].expand(-1, -1, 1000, -1)
    h = h0 + clean_seq(sim, ri, q, yaw, delta)
    v = {}
    if "natural" in variants:
        v["natural68"] = receive(h, snr, seed + 1)
        v["natural"] = v["natural68"][..., 34:]
    if "plant" in variants:                                  # strong current-site cue before the receiver (positive control)
        pos = sim.b.pos[ri[:, None], q]                      # [N, 5, 2] current site per stop
        dist = (pos - sim.b.stops[ri]).square().sum(-1)      # [N, 5]
        depth = .008 + .16 * torch.exp(-dist / 12.)
        ph = torch.rand(len(idx), 1, 1, device=dev, generator=torch.Generator(device=dev).manual_seed(int(seed + 3)))
        mod = torch.sin(2 * torch.pi * (.006 * torch.arange(1000, device=dev) + ph)) * depth[:, :, None]
        pattern = (torch.arange(52, device=dev) % 2) * 2 - 1
        v["plant"] = receive(h * (1 + mod[..., None] * pattern), snr, seed + 1)[..., 34:]
    if "off" in variants:
        v["off"] = receive(h0, snr, seed + 1)[..., 34:]
    if "swap" in variants:                                   # donor mission's site/yaw sequence, same motion and noise
        dn = M["donor"][idx]
        hs = h0 + clean_seq(sim, ri, T(M["q"][dn]).long(), T(M["yaw"][dn]).double(), delta)
        v["swap"] = receive(hs, snr, seed + 1)[..., 34:]
    return {k: x.float().cpu() for k, x in v.items()}


def check():
    """Zero displacement == t2 Sim.clean; later site change leaves earlier stops identical; amplitude slice."""
    rr = rooms("val")[:1]
    b = TL.L.Bank(rr, "cuda"); sim = TL.Sim(b)
    n = 4; ri = torch.zeros(n, dtype=torch.long, device="cuda")
    q0 = torch.tensor([0, 1, 2, 3], device="cuda")
    yaw = torch.rand(n, device="cuda", dtype=torch.float64) * 6
    delta = motion(sim, [0, 1, 2, 3], 7, n)
    a = sim.clean(ri, q0, yaw, delta)
    c = clean_seq(sim, ri, q0[:, None].expand(-1, 5), yaw[:, None].expand(-1, 5), delta)
    res = dict(stationary_max_abs_diff=float((a - c).abs().max()), scale=float(a.abs().max()))
    q = q0[:, None].expand(-1, 5).clone(); q2 = q.clone(); q2[:, 4] = (q2[:, 4] + 5) % len(rr[0]["positions"])
    y5 = yaw[:, None].expand(-1, 5)
    h0 = b.empty[ri, :, None].expand(-1, -1, 1000, -1)
    snr = torch.full((n,), 20., device="cuda", dtype=torch.float64)
    f1 = receive(h0 + clean_seq(sim, ri, q, y5, delta), snr, 11); f2 = receive(h0 + clean_seq(sim, ri, q2, y5, delta), snr, 11)
    res["earlier_stops_max_diff_after_later_site_change"] = float((f1[:, :4] - f2[:, :4]).abs().max())
    res["final_stop_diff_after_change"] = float((f1[:, 4] - f2[:, 4]).abs().max())
    g = torch.Generator(device="cuda").manual_seed(3)
    iq = TL.L.impair((h0 + c).flatten(0, 1), g, snr.repeat_interleave(5), return_iq=True)
    amp = iq.to(torch.complex64).abs()
    direct = summary(amp / amp.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-7)).view(-1, 5, 34)
    res["amplitude_slice_max_diff"] = float((feature(iq)[..., 34:] - direct).abs().max())
    assert res["stationary_max_abs_diff"] <= 1e-6 * max(1., res["scale"]) and res["earlier_stops_max_diff_after_later_site_change"] == 0.0
    assert res["final_stop_diff_after_change"] > 0 and res["amplitude_slice_max_diff"] == 0.0
    (RUN / "signal_check.json").write_text(json.dumps(res, indent=1))
    print(res)


def generate(part, bud):
    dst = RUN / f"signals_{part}.npz"
    assert not dst.exists()
    rr = rooms(part)
    M = dict(np.load(RUN / f"missions_{part}.npz"))
    assert [r["room"] for r in rr] == list(M["names"])
    b = TL.L.Bank(rr, "cuda"); sim = TL.Sim(b)
    v = {}
    t0 = time.time()
    for j in range(0, len(M["room"]), 24):
        if j % 960 == 0:
            bud.check(20); print(part, j, len(M["room"]), round(time.time() - t0, 1), flush=True)
        z = batch(sim, M, np.arange(j, min(j + 24, len(M["room"]))), SEED[part] * 1000 + j, VARIANTS[part])
        for k, x in z.items():
            v.setdefault(k, []).append(x)
    out = {k: torch.cat(x).numpy() for k, x in v.items()}
    for k, a in out.items():
        assert np.isfinite(a).all() and a.shape[:2] == (len(M["room"]), 5)
    with dst.open("xb") as f:
        np.savez_compressed(f, **out)
    print("saved", part, {k: a.shape for k, a in out.items()}, round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    g = budget()
    arg = sys.argv[1]
    est = dict(check=30, train=260, val=90, test=110)[arg]
    with g.Budget("T5 signals " + arg, est) as bud:
        bud.watchdog()
        if arg == "check":
            check()
        else:
            generate(arg, bud)

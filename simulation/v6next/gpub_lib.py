"""GPU-B-lite data pipeline: per-room path banks (CPU) and on-the-fly CSI synthesis on the GPU (torch).

Synthesis per sample (room, target position q, CSI position q_csi [= q, or a donor for shuffled / swap controls],
body yaw, motion class and parameters, body gain [1, or 0 for the no-person control], SNR):
  body(t, f) = sum_ij S_ij(yaw) A_i(t) B_j(t) C_i(f) C_j(f)   (H4-PO operator, torch port of body_hybrid_po;
               same Kirchhoff kernel, Fresnel coefficient, lit test and Fresnel phase; checked against numpy)
  clean CFR  = empty CFR(stop) + gain * body, 10 Hz -> 100 Hz linear interpolation
  ESP32      = noise (total-channel SNR) -> phase -> AGC (median gain, jitter 0.0629, steps) -> integer I/Q -> loss
  input      = |.| -> 25 Hz (4-packet means) -> AM1 (e20_lab.dyn, reference-free)
Model inputs only: AM1 CSI, per-stop geometry (stop and Tx in the route frame, Tx-known flag, elapsed time), causal
LiDAR maps, stop mask. Targets (route-frame positions) are labels only.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
import h4po_dataset as D  # noqa: E402
import body_hybrid_po as H  # noqa: E402

CACHE = Path("D:/kiroshi_cache/v6_next/gpub")
NP_ = 32                      # paths kept per set (99% power, padded)
SMAX = 5
MOTIONS = ("B", "BS", "L", "S")
FZ = json.loads((ROOT / "slam_out/v6_next/04_dataset_design/gpub_frozen.json").read_text())
ALL = json.loads((ROOT / "slam_out/v6_next/04_dataset_design/gpub_all_rooms.json").read_text())


def _rows(arr):
    r, _ = D.prune(arr, 0.99, NP_)
    out = np.zeros((NP_, 6))
    out[:len(r)] = r
    return out


def build_bank(rn):
    """CPU: pack one room's paths, maps and geometry. Returns None if any extraction file is missing."""
    z = lambda n: np.load(CACHE / f"{n}.npz") if (CACHE / f"{n}.npz").is_file() else None
    meta = FZ["rooms"][rn]
    room = z(f"room_{rn}")
    T = z(f"T_{rn}_c")
    if room is None or T is None:
        return None
    Q = meta["n_pos"]
    inc = np.stack([_rows(T[f"inc/{q}"]) for q in range(Q)])                   # [Q, 32, 6]
    outs, empt = [], []
    for s in meta["stops"]:
        S_ = z(f"S_{rn}_{s}")
        E_ = T if s == "c" else z(f"E_{rn}_{s}")
        if S_ is None or E_ is None:
            return None
        outs.append(np.stack([_rows(S_[f"out/{q}"]) for q in range(Q)]))
        empt.append(D.empty_cfr(E_["txrx"]))
    R = ALL[rn]
    import gpua_plan as GP
    uh, nh = GP.route_frame(R)
    return dict(room=rn, inc=inc, out=np.stack(outs), empty=np.stack(empt), maps=room["maps"], stops=room["stops"], tx=room["tx"],
                t_end=room["t_end"], windows=room["windows"], positions=room["positions"],
                pos_world=np.asarray(R["positions_world"][:Q], float), yaw0=float(math.atan2(uh[1], uh[0])),
                n_stops=len(meta["stops"]), design=meta["design"], part=meta["part"], building=meta["building"])


class Bank:
    """All rooms on one device."""

    def __init__(self, rooms, dev):
        self.dev, self.rooms = dev, [r["room"] for r in rooms]
        T = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=dev)
        nR = len(rooms)
        Qm = max(r["inc"].shape[0] for r in rooms)
        self.Q = torch.tensor([r["inc"].shape[0] for r in rooms], device=dev)
        self.inc = torch.zeros(nR, Qm, NP_, 6, device=dev, dtype=torch.float64)
        self.out = torch.zeros(nR, SMAX, Qm, NP_, 6, device=dev, dtype=torch.float64)
        self.empty = torch.zeros(nR, SMAX, 52, device=dev, dtype=torch.complex64)
        self.maps = torch.zeros(nR, SMAX, 3, 96, 96, device=dev, dtype=torch.uint8)
        self.stops = torch.zeros(nR, SMAX, 2, device=dev)
        self.tx = torch.zeros(nR, 2, device=dev)
        self.t_end = torch.zeros(nR, SMAX, device=dev)
        self.win = torch.zeros(nR, SMAX, 2, device=dev, dtype=torch.long)
        self.mask = torch.zeros(nR, SMAX, device=dev)
        self.pos = torch.zeros(nR, Qm, 2, device=dev)
        self.posw = torch.zeros(nR, Qm, 2, device=dev, dtype=torch.float64)
        self.yaw0 = torch.zeros(nR, device=dev)
        for i, r in enumerate(rooms):
            q, s = r["inc"].shape[0], r["n_stops"]
            self.inc[i, :q] = T(r["inc"], torch.float64)
            self.out[i, :s, :q] = T(r["out"], torch.float64)
            self.empty[i, :s] = T(r["empty"], torch.complex64)
            self.maps[i, :s] = T(r["maps"], torch.uint8)
            self.stops[i, :s] = T(r["stops"]); self.tx[i] = T(r["tx"]); self.t_end[i, :s] = T(r["t_end"])
            self.win[i, :s] = T(r["windows"], torch.long); self.mask[i, :s] = 1
            self.pos[i, :q] = T(r["positions"]); self.posw[i, :q] = T(r["pos_world"], torch.float64); self.yaw0[i] = r["yaw0"]
        self.meta = [{k: r[k] for k in ("room", "design", "part", "building", "n_stops")} for r in rooms]


class Body:
    """Torch PO operator (parts body, all parts merged; per-patch lit test as in body_hybrid_po)."""

    def __init__(self, dev):
        import gpua_eval as E
        P = np.concatenate([p for p, _, _ in E.PARTS]); N = np.concatenate([n for _, n, _ in E.PARTS]); A = np.concatenate([a for _, _, a in E.PARTS])
        f32 = torch.float32 if dev != "cpu" else torch.float64          # GPU: single precision (phase error ~1e-5 rad)
        self.dt = f32
        self.P = torch.as_tensor(P, device=dev, dtype=f32); self.N = torch.as_tensor(N, device=dev, dtype=f32)
        self.A = torch.as_tensor(A, device=dev, dtype=f32)
        self.eps = complex(H.BP.MUSCLE)
        self.K = H.K

    def S(self, ki, kj, Li, Lj, ref, yaw):
        """ki [B,I,3], kj [B,J,3] (world), Li [B,I], Lj [B,J] (m), ref [B,3] world torso point, yaw [B] -> [B,I,J]."""
        ki, kj, Li, Lj, ref, yaw = (t.to(self.dt) for t in (ki, kj, Li, Lj, ref, yaw))
        c, s = torch.cos(yaw), torch.sin(yaw)
        R = torch.zeros(len(yaw), 3, 3, device=yaw.device, dtype=self.dt)
        R[:, 0, 0], R[:, 0, 1], R[:, 1, 0], R[:, 1, 1], R[:, 2, 2] = c, -s, s, c, 1.0
        Pw = torch.einsum("bij,pj->bpi", R, self.P)
        Pw = Pw + torch.stack([ref[:, 0], ref[:, 1], torch.zeros_like(ref[:, 0])], 1)[:, None]
        Nw = torch.einsum("bij,pj->bpi", R, self.N)
        d = Pw - ref[:, None]                                                    # [B,P,3]
        dd = (d ** 2).sum(-1)
        pin = torch.einsum("bik,bpk->bip", ki, d); pout = torch.einsum("bjk,bpk->bjp", kj, d)
        phi = pin + (dd[:, None] - pin ** 2) / (2 * Li[..., None].clamp_min(1e-3))
        psi = pout - (dd[:, None] - pout ** 2) / (2 * Lj[..., None].clamp_min(1e-3))
        nki = torch.einsum("bik,bpk->bip", ki, Nw); nks = torch.einsum("bjk,bpk->bjp", kj, Nw)
        lit = (nki < 0).to(self.dt)
        ci = (-nki).clamp(0, 1)
        cdt = torch.complex64 if self.dt == torch.float32 else torch.complex128
        root = torch.sqrt(torch.as_tensor(self.eps, dtype=cdt, device=ki.device) - (1 - ci ** 2))
        Rf = (ci - root) / (ci + root)
        X = lit * self.A[None, None] * torch.exp(-1j * self.K * phi)
        Y = torch.exp(1j * self.K * psi)
        S = torch.einsum("bip,bjp->bij", X * (1 + Rf), Y * nks) + torch.einsum("bip,bjp->bij", X * (1 - Rf) * nki, Y)
        return (1j * self.K / H.LAM) * S


def motion(kind, n10, gen, B, dev):
    """[B, n10, 3] rigid displacement at 10 Hz over the whole mission (micro_parts statistics: breathing 0.5-1.5 cm
    0.2-0.4 Hz per axis; shifts 0.3-1.2 cm 0.5-1.5 Hz; lean 5-12 cm sin^3 with 5-15 s period; sway 1 cm low-pass)."""
    t = torch.arange(n10, device=dev, dtype=torch.float64)[None, :, None] / 10.0
    U = lambda lo, hi: lo + (hi - lo) * torch.rand(B, 1, 2, generator=gen, device=dev, dtype=torch.float64)
    br = U(0.005, 0.015) * torch.sin(2 * math.pi * U(0.2, 0.4) * t + U(0, 6.3))
    sh = U(0.003, 0.012) * torch.sin(2 * math.pi * U(0.5, 1.5) * t + U(0, 6.3))
    le = U(0.05, 0.12) * torch.sin(2 * math.pi * t / U(5, 15) + U(0, 6.3)) ** 3
    w = torch.randn(B, n10, 2, generator=gen, device=dev, dtype=torch.float64)
    kern = torch.exp(-torch.arange(60, device=dev, dtype=torch.float64) / 12.0).flip(0)[None, None]   # AR(1), tau 1.2 s
    sw = torch.nn.functional.conv1d(torch.nn.functional.pad(w.permute(0, 2, 1).reshape(B * 2, 1, n10), (59, 0)), kern)
    sw = sw.reshape(B, 2, n10).permute(0, 2, 1)
    sw = sw / (sw.std(1, keepdim=True) + 1e-9) * 0.01
    k = torch.as_tensor([MOTIONS.index(x) for x in kind], device=dev)[:, None, None]
    d = torch.where(k == 0, br, torch.where(k == 1, br + sw, torch.where(k == 2, br + sh + le, torch.zeros_like(br))))
    return torch.cat([d, torch.zeros(B, n10, 1, device=dev, dtype=torch.float64)], -1)


def impair(h, gen, snr_db, *, return_iq=False):
    """Default amplitude, or the same impaired packet stream before taking magnitudes."""
    N, T, K = h.shape
    dev = h.device
    h = h.to(torch.complex128)
    p = (h.abs() ** 2).mean((1, 2), keepdim=True)
    sd = torch.sqrt(p / 10 ** (snr_db[:, None, None] / 10) / 2)
    h = h + sd * torch.complex(torch.randn(N, T, K, generator=gen, device=dev, dtype=torch.float64),
                               torch.randn(N, T, K, generator=gen, device=dev, dtype=torch.float64))
    k = torch.arange(K, device=dev) - K / 2
    h = h * torch.exp(1j * (2 * math.pi * torch.rand(N, T, 1, generator=gen, device=dev, dtype=torch.float64)
                            + 0.0037 * torch.randn(N, T, 1, generator=gen, device=dev, dtype=torch.float64) * k))
    g = 13.34 / (h.abs().median(-1, keepdim=True).values + 1e-12)
    rate = 0.02 * torch.rand(N, 1, generator=gen, device=dev, dtype=torch.float64)
    steps = torch.cumsum((torch.rand(N, T, generator=gen, device=dev, dtype=torch.float64) < rate).long(), 1)
    table = 0.1 * torch.randn(N, T + 1, generator=gen, device=dev, dtype=torch.float64)
    g = g * torch.exp(0.0629 * torch.randn(N, T, 1, generator=gen, device=dev, dtype=torch.float64) + torch.gather(table, 1, steps)[..., None])
    h = h * g
    h = torch.complex(torch.round(h.real), torch.round(h.imag))
    keep = torch.rand(N, T, generator=gen, device=dev) >= 0.005
    keep[:, 0] = True
    ar = torch.arange(T, device=dev).expand(N, T)
    src = torch.cummax(torch.where(keep, ar, torch.zeros_like(ar)), 1).values
    packets = torch.gather(h, 1, src[..., None].expand(N, T, K))
    return packets if return_iq else packets.abs().float()


class Synth:
    def __init__(self, bank, dev):
        self.b, self.dev, self.body = bank, dev, Body(dev)
        self.f = torch.as_tensor(D.F_ABS, device=dev)

    def batch(self, ri, q, q_csi, yaw_route, motion_kind, gain, snr_db, gen, planted=False, csi_clean=False):
        """Returns model inputs (x, geo, maps, mask) and targets [B,2] (route frame). ri, q, q_csi: LongTensor [B]."""
        from e20_lab import dyn
        b, dev = self.b, self.dev
        B = len(ri)
        n10 = int(b.win[ri, :, 1].max()) // 10 + 2
        delta = motion(motion_kind, n10, gen, B, dev)
        yaw = (yaw_route + b.yaw0[ri]).to(torch.float64)
        ref = torch.cat([b.posw[ri, q_csi], torch.full((B, 1), 1.10, device=dev, dtype=torch.float64)], 1)
        xs = []
        for s in range(SMAX):
            on = b.mask[ri, s] > 0
            inc = b.inc[ri, q_csi]; out = b.out[ri, s, q_csi]
            ki, kj = inc[..., 3:6], -out[..., 3:6]
            ai = torch.complex(inc[..., 0], inc[..., 1]); bj = torch.complex(out[..., 0], out[..., 1])
            S = self.body.S(ki, kj, inc[..., 2] * D.C0, out[..., 2] * D.C0, ref, yaw)              # [B,I,J]
            cdt = S.dtype
            Ci = (ai[..., None] * torch.exp(-2j * math.pi * self.f[None, None] * inc[..., 2:3])).to(cdt)   # [B,I,F]
            Cj = (bj[..., None] * torch.exp(-2j * math.pi * self.f[None, None] * out[..., 2:3])).to(cdt)
            ki_, kj_ = ki.to(S.real.dtype), kj.to(S.real.dtype)
            k0 = b.win[ri, s, 0]
            idx = (k0[:, None] // 10 + torch.arange(101, device=dev)[None]).clamp(max=n10 - 1)   # 10 Hz samples covering 10 s
            dl = torch.gather(delta, 1, idx[..., None].expand(-1, -1, 3)).to(S.real.dtype)      # [B,101,3]
            A = torch.exp(-1j * self.body.K * torch.einsum("btk,bik->bti", dl, ki_))
            Bm = torch.exp(1j * self.body.K * torch.einsum("btk,bjk->btj", dl, kj_))
            M = torch.einsum("bij,btj,bjf->btif", S, Bm, Cj)
            body10 = torch.einsum("bti,bif,btif->btf", A, Ci, M)                                 # [B,101,F]
            tt = torch.arange(1000, device=dev, dtype=S.real.dtype) / 10.0
            i0 = tt.floor().long().clamp(max=99); w = (tt - i0)[None, :, None]
            body = body10[:, i0] * (1 - w) + body10[:, i0 + 1] * w
            h = b.empty[ri, s][:, None, :].to(cdt) + gain[:, None, None].to(S.real.dtype) * body
            if planted:                                       # positive control: target coordinates written into the CSI
                tq = b.pos[ri, q]
                m = torch.sin(2 * math.pi * 0.3 * torch.arange(1000, device=dev) / 100.0)[None, :, None]
                dx = (0.05 * (tq[:, 0] + 7.2) / 14.4)[:, None, None]; dy = (0.05 * (tq[:, 1] + 7.2) / 14.4)[:, None, None]
                sel = torch.zeros(52, device=dev); sel[:26] = 1
                h = h * (1 + m * (dx * sel + dy * (1 - sel)))
            amp = h.abs().float() if csi_clean else impair(h.to(torch.complex64), gen, snr_db)
            amp = amp.reshape(B, 250, 4, 52).mean(2)
            x = dyn(amp)
            xs.append(torch.where(on[:, None, None], x, torch.zeros_like(x)))
        x = torch.stack(xs, 1)
        geo = torch.cat([b.stops[ri], b.tx[ri][:, None].expand(-1, SMAX, 2), torch.ones(B, SMAX, 1, device=dev),
                         b.t_end[ri][..., None] / 60.0], -1) * b.mask[ri][..., None]
        maps = b.maps[ri].float()
        return x.float(), geo.float(), maps, b.mask[ri], b.pos[ri, q]

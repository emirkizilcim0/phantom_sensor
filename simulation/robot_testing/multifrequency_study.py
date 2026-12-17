"""Multi-frequency Wi-Fi sensing, simulation only (Task 8, 13 Dec 2026). DEVELOPMENT ROOMS ONLY. Rules:
slam_out/complex_csi/rules.txt (multi-frequency part). Nothing installed; no firmware change.

Same transmitter, same robot receiver, same matched hidden-person scenes as the spatial feasibility plan.
Rendered (complex CFR, version mf_v1) at the stop c (and s1, s3): channels 1 / 6 / 11 (2.412 / 2.437 / 2.462 GHz,
52 subcarriers each) and one HT40 acquisition (114 subcarriers over 40 MHz centred at 2.452 GHz, coherent inside one
packet - the ESP32 supports HT40 CSI when both ends use HT40).

Equal acquisition: 10 s = 1000 packets per stop in every configuration. Channel hopping is SEQUENTIAL in time
(the person keeps breathing / moving between segments); every segment gets its own ESP32 impairments (independent
common phase, gain, no phase coherence across channels) and 5 packets are lost at each channel switch.
   A single channel (ch 11, 1000 packets)       B same channel, 3 segments (333 each, independent offsets)
   C two channels (1 + 11, 500 each)            D three channels (1 / 6 / 11, 333 each)
   E learned channel selection (gated)          F learned cross-frequency attention fusion
   G HT40 (1000 packets, 114 subcarriers)
Model: a shared per-segment encoder (learned, raw I/Q), a learned channel embedding, cross-segment attention
with learned reliability pooling. No channel stitching, no frequency-to-distance formula.

    python simulation/robot_testing/multifrequency_study.py render --rooms 0-11     (GPU, wait until free)
    python simulation/robot_testing/multifrequency_study.py evaluate
    python simulation/robot_testing/multifrequency_study.py smoke                    (CPU)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing")]
from simulation import s3dis_robot_mission as sim  # noqa: E402

OUT_DIR = Path("D:/kiroshi_cache/multifrequency/mf_v1")
PLAN = ROOT / "slam_out/spatial/plan.json"
RES = ROOT / "slam_out/multifrequency"
CHANNELS = (2.412e9, 2.437e9, 2.462e9)
HT40_CENTRE, HT40_SC = 2.452e9, 114
OBS = (0, 1, 2)                                            # s1, c, s3 (first 10 s visit of each)


def render_room(room, rays=200000):
    import spatial_feasibility as sf
    from simulation.robot_testing import sionna_robot_experiment as rt
    out = OUT_DIR / f"{room['name']}.npz"
    if out.is_file():
        return room["name"], "exists"
    t0 = perf_counter()
    win = sim.load_window(room["area"], room["window"])
    walls, furniture = sim.scene_boxes(win)
    scen = [s for s in sf.scenarios(room) if s["kind"] in ("matched", "empty")]
    stops = [np.array(s) for s in room["stops"]]
    ch = np.zeros((len(scen), len(OBS), len(CHANNELS), 1000, 52), np.complex64)
    ht = np.zeros((len(scen), len(OBS), 1000, HT40_SC), np.complex64)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="mf_", dir=OUT_DIR) as md:
        scene, movers = sim.build_scene(rt, Path(md), win, walls, furniture, with_human=1, wall_material=room["wall_material"])
        tx = rt.Transmitter(name="tx", position=[0.0, 0.0, sim.TX_HEIGHT])
        rx = rt.Receiver(name="rx", position=[float(stops[1][0]), float(stops[1][1]), sim.RX_HEIGHT])
        scene.add(tx)
        scene.add(rx)
        body, zb = movers[sim.human_names(1)[0]]
        robot, zr = movers["robot"]
        far = win.origin + win.size / 2 + np.array([sim.AWAY, 0.0])
        solver = rt.PathSolver(deterministic=True)
        f20 = rt.subcarrier_frequencies(52, 312.5e3)
        f40 = rt.subcarrier_frequencies(HT40_SC, 312.5e3)
        for i, sc in enumerate(scen):
            srng = np.random.default_rng([room["seed"], i, 11])
            txy = room["tx"][sc["tx_key"]]
            tx.position = [float(txy[0]), float(txy[1]), sim.TX_HEIGHT]
            base = None if sc["person"] is None else np.array(sc["person"], float)
            micro = sim.micro_motion(60 * 100, srng, 0.01)
            for oi, o in enumerate(OBS):
                p = stops[sf.OBS_STOP[o]]
                robot.position = [float(p[0]), float(p[1]), zr]
                rx.position = [float(p[0]), float(p[1]), sim.RX_HEIGHT]
                for j in range(0, 1000, 50):
                    if base is None:
                        body.position, body.velocity = [float(far[0]), float(far[1]), zb], [0.0, 0.0, 0.0]
                    else:
                        k = sf.OBS_T0[o] * 100 + j
                        h = base + micro[k]
                        v = (micro[k + 10] - micro[k]) / 0.1
                        body.position, body.velocity = [float(h[0]), float(h[1]), zb], [float(v[0]), float(v[1]), 0.0]
                    for ci, fc in enumerate(list(CHANNELS) + [HT40_CENTRE]):
                        scene.frequency = float(fc)
                        paths = solver(scene=scene, max_depth=5, samples_per_src=rays, los=True, specular_reflection=True,
                                       diffuse_reflection=False, refraction=True, seed=1)
                        f = f40 if ci == len(CHANNELS) else f20
                        c = paths.cfr(frequencies=f, sampling_frequency=100, num_time_steps=50, out_type="numpy")[0, 0, 0, 0]
                        if ci == len(CHANNELS):
                            ht[i, oi, j:j + 50] = c
                        else:
                            ch[i, oi, ci, j:j + 50] = c
            print(f"  {room['name']} scenario {i + 1}/{len(scen)} ({perf_counter() - t0:.0f}s)", flush=True)
    np.savez_compressed(out, ch=ch, ht40=ht, version="mf_v1", meta=json.dumps(dict(room=room, scenarios=scen)))
    return room["name"], f"ok ({perf_counter() - t0:.0f}s)"


def render(args):
    rooms = json.loads(PLAN.read_text())["dev"]
    a, b = (int(x) for x in args.rooms.split("-"))
    for r in rooms[a:b + 1]:
        print(*render_room(r, args.rays), flush=True)


# =========================================================================== acquisition schedules (equal packets)
# 13 Dec fix (independent review): every configuration now gives the model exactly 3 tokens x 200 packets = 600 packets
# (before: 200 / 400 / 600 depending on the configuration), and D / E / F are genuinely different fusion models.
WIN = ((0, 328), (338, 666), (676, 1000))                  # three consecutive segments of one 10 s acquisition
CONFIGS = {   # name: (tokens [(position index, channel index, segment)], fusion)   positions: 0 s1, 1 c, 2 s3
    "A1 channel 1 only": ([(1, 0, 0), (1, 0, 1), (1, 0, 2)], "attention"),
    "A6 channel 6 only": ([(1, 1, 0), (1, 1, 1), (1, 1, 2)], "attention"),
    "A11 channel 11 only": ([(1, 2, 0), (1, 2, 1), (1, 2, 2)], "attention"),
    "B channel 11, 3 segments with independent offsets": ([(1, 2, 0), (1, 2, 1), (1, 2, 2)], "attention+reimpair"),
    "C channels 1 + 11": ([(1, 0, 0), (1, 2, 1), (1, 2, 2)], "attention"),
    "D channels 1 / 6 / 11, mean pooling": ([(1, 0, 0), (1, 1, 1), (1, 2, 2)], "mean"),
    "E channels 1 / 6 / 11, learned gate": ([(1, 0, 0), (1, 1, 1), (1, 2, 2)], "gate"),
    "F channels 1 / 6 / 11, cross-frequency attention": ([(1, 0, 0), (1, 1, 1), (1, 2, 2)], "attention"),
    "G HT40 (114 subcarriers)": ([(1, 3, 0), (1, 3, 1), (1, 3, 2)], "attention"),
}
POSITION_CONFIGS = {   # equal budget: 3 tokens x 200 packets; positions s1 / c / s3, channels 1 / 6 / 11
    "1 frequency, 1 position": ([(1, 2, 0), (1, 2, 1), (1, 2, 2)], "attention"),
    "3 frequencies, 1 position": ([(1, 0, 0), (1, 1, 1), (1, 2, 2)], "attention"),
    "1 frequency, 3 positions": ([(0, 2, 0), (1, 2, 1), (2, 2, 2)], "attention"),
    "3 frequencies, 3 positions": ([(0, 0, 0), (1, 1, 1), (2, 2, 2)], "attention"),
}


def acquire(sample, tokens, fusion, rng):
    """-> list of (I/Q segment [n, sc] complex, channel id, position [2]). One acquisition per (position, channel) gets
    one set of ESP32 impairments (a continuous recording); "reimpair" gives every segment its own (channel re-tuning).
    5 packets are lost at each channel switch (segment boundaries)."""
    from complex_csi_study import esp32_impair
    cache, out = {}, []
    for pos, chan, seg in tokens:
        a, b = WIN[seg]
        if fusion.endswith("reimpair") or (pos, chan) not in cache:
            raw = sample["ht"][pos] if chan == 3 else sample["ch"][pos, chan]
            cache[(pos, chan)] = esp32_impair(raw, rng)
        out.append((cache[(pos, chan)][a:b], chan, sample["stops"][pos]))
    return out


class MultiFreqNet:
    """Shared learned segment encoder (subcarrier attention on raw I/Q, 200-packet crop) + learned channel embedding +
    learned position embedding; fusion over the 3 tokens: "mean" (D), "gate" (E: learned weights, no attention) or
    "attention" (cross-token attention + learned pooling). One logit (left / right or presence)."""

    def __init__(self, n_sc=52, fusion="attention"):
        import torch
        from torch import nn

        from models.complex_csi_net import SubcarrierAttention
        self.torch, self.n_sc, self.fusion = torch, n_sc, fusion.replace("+reimpair", "")
        self.enc = SubcarrierAttention(4, 200)
        if n_sc != 52:
            self.enc.pos = nn.Parameter(torch.randn(n_sc, 48) * 0.02)
            self.enc.norm = nn.BatchNorm1d(2 * n_sc)
        self.chan = nn.Embedding(4, 48)
        self.posp = nn.Linear(2, 48)
        layer = nn.TransformerEncoderLayer(48, 4, 96, dropout=0.1, batch_first=True)
        self.cross = nn.TransformerEncoder(layer, 1) if self.fusion == "attention" else None
        self.rel = nn.Linear(48, 1)
        self.out = nn.Sequential(nn.Linear(48 + 4, 32), nn.ReLU(), nn.Linear(32, 1))
        self.mods = nn.ModuleList([self.enc, self.chan, self.posp, self.rel, self.out] + ([self.cross] if self.cross is not None else []))

    def parameters(self):
        return self.mods.parameters()

    def logits(self, segs, chan, pos, geo):      # segs [B, S, 200, sc, 2], chan [S], pos [B, S, 2]
        b, s = segs.shape[:2]
        e = self.enc.encode(segs.reshape(b * s, *segs.shape[2:])).reshape(b, s, -1)
        e = e + self.chan(self.torch.as_tensor(chan))[None] + self.posp(pos)
        if self.cross is not None:
            e = self.cross(e)
        if self.fusion == "mean":
            pooled = e.mean(1)
        else:
            w = self.torch.softmax(self.rel(e).squeeze(-1) * (5.0 if self.fusion == "gate" else 1.0), -1)
            pooled = (w[..., None] * e).sum(1)
        return self.out(self.torch.cat([pooled, geo], -1)).squeeze(-1)


def segments_tensor(acqs, rng, train):
    """acqs: per sample the list from acquire() -> [B, S, 200, sc, 2] float, channel ids [S], positions [B, S, 2]."""
    x, pos, chans = [], [], None
    for segs in acqs:
        row = []
        for iq, c, p in segs:
            a = rng.integers(0, len(iq) - 200 + 1) if train else (len(iq) - 200) // 2
            row.append(iq[a:a + 200] / 13.3)
        x.append(np.stack(row))
        pos.append(np.stack([p for _, _, p in segs]))
        chans = [c for _, c, _ in segs]
    x = np.stack(x)
    return np.stack([x.real, x.imag], -1).astype(np.float32), chans, np.stack(pos).astype(np.float32)


def load_samples():
    import spatial_feasibility as sf
    out = []
    for f in sorted(OUT_DIR.glob("dev_*.npz")):
        d = np.load(f, allow_pickle=True)
        meta = json.loads(str(d["meta"]))
        room = meta["room"]
        to = sf.frame(np.array(room["c"]), np.array(room["u"]))
        stops = np.array([to(s) / 5.0 for s in room["stops"]], np.float32)
        for i, sc in enumerate(meta["scenarios"]):
            txy = np.array(room["tx"][sc["tx_key"]])
            out.append(dict(room=room["name"], kind=sc["kind"], y=sc["label"], ch=d["ch"][i], ht=d["ht40"][i], stops=stops,
                            geo=np.r_[to(txy), np.linalg.norm(txy - np.array(room["c"])), room["spacing"]].astype(np.float32)))
    return out


def run_configs(samples, configs, task, args, unit="group"):
    """Leave-one-UNIT-out (13 Dec fix: "group" = overlapping development windows merged, primary; "building" =
    building-held-out, secondary); task "side" (matched, left / right) or "presence" (matched person vs empty)."""
    from complex_csi_study import fold_units
    import torch
    from sklearn.metrics import roc_auc_score
    S = [s for s in samples if s["kind"] == "matched"] if task == "side" else [s for s in samples if s["kind"] in ("matched", "empty")]
    lab = np.array([float(s["y"]) if task == "side" else float(s["kind"] == "matched") for s in S])
    umap = fold_units(sorted({s["room"] for s in S}), unit)
    for s_ in S:
        s_["unit"] = umap[s_["room"]]
    rooms = sorted({s["unit"] for s in S})
    res = {}
    for name, (tokens, fusion) in configs.items():
        score = np.zeros(len(S))
        n_sc = HT40_SC if tokens[0][1] == 3 else 52
        for fi, held in enumerate(rooms):
            rng = np.random.default_rng(fi)
            tr = [k for k, s in enumerate(S) if s["unit"] != held]
            te = [k for k, s in enumerate(S) if s["unit"] == held]
            torch.manual_seed(100 + fi)
            m = MultiFreqNet(n_sc=n_sc, fusion=fusion)
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-3)
            for ep in range(args.epochs):
                m.mods.train()
                for b0 in range(0, len(tr), 16):
                    batch = [tr[k] for k in rng.permutation(len(tr))[b0:b0 + 16]]
                    x, chans, pos = segments_tensor([acquire(S[k], tokens, fusion, rng) for k in batch], rng, True)
                    l = torch.nn.functional.binary_cross_entropy_with_logits(
                        m.logits(torch.from_numpy(x), chans, torch.from_numpy(pos), torch.from_numpy(np.stack([S[k]["geo"] for k in batch]))),
                        torch.from_numpy(lab[batch].astype(np.float32)))
                    opt.zero_grad()
                    l.backward()
                    opt.step()
            m.mods.eval()                                        # 13 Dec fix: frozen BatchNorm, no Dropout
            with torch.no_grad():
                for k in te:
                    x, chans, pos = segments_tensor([acquire(S[k], tokens, fusion, np.random.default_rng(10_000 + k))], rng, False)
                    score[k] = float(m.logits(torch.from_numpy(x), chans, torch.from_numpy(pos), torch.from_numpy(S[k]["geo"][None]))[0])
        per_room = {}
        for r in rooms:
            idx = [k for k, s in enumerate(S) if s["unit"] == r]
            per_room[r] = float(np.mean((score[idx] > 0) == (lab[idx] > 0.5))) if task == "side" else \
                (float(roc_auc_score(lab[idx], score[idx])) if 0 < lab[idx].mean() < 1 else None)
        res[name] = dict(accuracy=float(np.mean((score > 0) == (lab > 0.5))), per_room=per_room, packets_per_prediction=600,
                         distinct_packets_per_decision=600, fold_unit=unit, units=len(rooms))
        if task == "presence":
            res[name]["auc"] = float(roc_auc_score(lab, score))
        print(task, name, {k: round(v, 3) for k, v in res[name].items() if isinstance(v, float)}, flush=True)
    return res, rooms


def paired(res, a, b, n=2000):
    rng = np.random.default_rng(0)
    rooms = [r for r in res[a]["per_room"] if res[a]["per_room"][r] is not None and res[b]["per_room"][r] is not None]
    d = np.array([res[a]["per_room"][r] - res[b]["per_room"][r] for r in rooms])
    bs = [rng.choice(d, len(d)).mean() for _ in range(n)]
    return dict(diff=round(float(d.mean()), 4), ci95=[round(float(np.quantile(bs, q)), 4) for q in (0.025, 0.975)], rooms=len(rooms))


def evaluate(args):
    import torch
    torch.set_num_threads(2)
    samples = load_samples()
    if not samples:
        raise SystemExit("no multi-frequency renders yet (GPU)")
    side, rooms = run_configs(samples, CONFIGS, "side", args)
    singles = ["A1 channel 1 only", "A6 channel 6 only", "A11 channel 11 only"]
    best_single = max(singles, key=lambda k: side[k]["accuracy"])
    F = "F channels 1 / 6 / 11, cross-frequency attention"
    res = dict(rooms=len(rooms), task="matched left / right at the centre stop, 600 packets per prediction", configs=side,
               paired={f"F - best single ({best_single})": paired(side, F, best_single),
                       "F - B (same channel, repeated)": paired(side, F, "B channel 11, 3 segments with independent offsets"),
                       "F - D (mean pooling)": paired(side, F, "D channels 1 / 6 / 11, mean pooling")},
               rule="slam_out/complex_csi/rules.txt (multi-frequency): 3 channels must beat the best single channel AND the "
                    "same-channel repeats by >= 5 points with the interval above 0")
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "multifrequency_dev.json").write_text(json.dumps(res, indent=1) + "\n")
    pos = {}
    for task, unit in (("side", "group"), ("presence", "group"), ("side", "building"), ("presence", "building")):
        r, _ = run_configs(samples, POSITION_CONFIGS, task, args, unit)
        key = "accuracy" if task == "side" else "auc"
        pos[f"{task} ({unit}-held-out)"] = dict(configs=r, paired={
            "3 freq 1 pos - 1 freq 1 pos": paired(r, "3 frequencies, 1 position", "1 frequency, 1 position"),
            "1 freq 3 pos - 1 freq 1 pos": paired(r, "1 frequency, 3 positions", "1 frequency, 1 position"),
            "3 freq 3 pos - 1 freq 3 pos": paired(r, "3 frequencies, 3 positions", "1 frequency, 3 positions")}, metric=key)
    (RES / "frequency_position_dev.json").write_text(json.dumps(pos, indent=1) + "\n")


def smoke(args):
    """CPU: equal packets per configuration, distinct fusion models, deterministic evaluation."""
    import torch
    rng = np.random.default_rng(0)
    sample = dict(ch=(np.exp(1j * np.linspace(0, 6, 52))[None, None, None] * np.ones((3, 3, 1000, 1))) * 1e-4,
                  ht=np.exp(1j * np.linspace(0, 12, HT40_SC))[None, None] * np.ones((3, 1000, 1)) * 1e-4,
                  stops=np.array([[-0.3, 0], [0, 0], [0.3, 0]], np.float32), geo=np.zeros(4, np.float32))
    for name, (tokens, fusion) in {**CONFIGS, **POSITION_CONFIGS}.items():
        acq = acquire(sample, tokens, fusion, rng)
        x, chans, pos = segments_tensor([acq, acq], rng, False)
        torch.manual_seed(0)
        m = MultiFreqNet(n_sc=HT40_SC if tokens[0][1] == 3 else 52, fusion=fusion)
        m.mods.eval()
        with torch.no_grad():
            a1 = m.logits(torch.from_numpy(x), chans, torch.from_numpy(pos), torch.zeros(2, 4))
            a2 = m.logits(torch.from_numpy(x), chans, torch.from_numpy(pos), torch.zeros(2, 4))
        print(f"{name:52s} packets {x.shape[1] * x.shape[2]} channels {chans} fusion {m.fusion:9s} "
              f"params {sum(p.numel() for p in m.parameters())} deterministic {bool(torch.equal(a1, a2))}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("render", "evaluate", "smoke"))
    ap.add_argument("--rooms", default="0-11")
    ap.add_argument("--rays", type=int, default=200000)
    ap.add_argument("--epochs", type=int, default=8)
    args = ap.parse_args()
    os.chdir(ROOT)
    {"render": render, "evaluate": evaluate, "smoke": smoke}[args.mode](args)


if __name__ == "__main__":
    main()

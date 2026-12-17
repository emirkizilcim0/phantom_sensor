"""Complex CSI in simulation (Tasks 6-7, 13 Dec 2026). DEVELOPMENT ROOMS ONLY: never touches the sealed test rooms
of slam_out/spatial/plan.json. Rules: slam_out/complex_csi/rules.txt (simulation part below). Nothing installed.

render   for each development room of the spatial plan: the same route (s1, c, s3), Tx configurations, matched
         left / right hidden breathing person and empty scenarios as simulation/robot_testing/spatial_feasibility.py,
         but the Sionna channel frequency response is kept COMPLEX (before np.abs), at one or several carriers:
            --carriers 2.462e9               (channel 11, the real recordings' channel)
            --carriers 2.412e9,2.437e9,2.462e9 (channels 1 / 6 / 11; simulation/robot_testing/multifrequency_study.py)
         -> D:/kiroshi_cache/complex_csi/sim_v1/<room>.npz  (complex64 [scenario, obs, carrier, 1000, 52])
         Version tag sim_v1; existing datasets are not touched.
impair   ESP32 impairments applied on the fly (training / evaluation inputs, never stored over the clean CFR),
         fitted from real recordings (slam_out/complex_csi/esp32_impairments.json): random common phase per packet,
         per-packet phase slope (sd 0.0037 rad/subcarrier), automatic gain control to I/Q magnitude ~13 with
         per-packet gain jitter (sd 6%) and occasional steps, integer quantisation of I and Q, thermal noise, and
         lost packets (previous packet held).
evaluate configurations 1-9 of the brief with LEARNED encoders (models/complex_csi_net.py) on room-level
         cross-validation over the development rooms only:
            1 map only | 2 map + shuffled complex | 3 one-stop amplitude | 4 one-stop raw I/Q | 5 one-stop
            subcarrier attention | 6 three-stop amplitude | 7 three-stop complex | 8 three-stop amp + complex |
            9 three observations at c (equal time)
         The per-observation encoder is shared across stops (same weights), and the stop geometry (route frame) is
         an input of the fusion layer, so the network may learn how the CSI changes with the robot's movement.

    python simulation/robot_testing/complex_csi_study.py render --rooms 0-11 [--carriers 2.462e9]
    python simulation/robot_testing/complex_csi_study.py evaluate
    python simulation/robot_testing/complex_csi_study.py smoke          (CPU: impairments + model shapes, no render)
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

OUT_DIR = Path("D:/kiroshi_cache/complex_csi/sim_v1")
PLAN = ROOT / "slam_out/spatial/plan.json"
RES = ROOT / "slam_out/complex_csi"
IMP = json.loads((RES / "esp32_impairments.json").read_text()) if (RES / "esp32_impairments.json").is_file() else {}


# =========================================================================== rendering (GPU; wait for it to be free)
def render_room(room, carriers, rays=200000, out_dir=OUT_DIR, scen_filter=None):
    import spatial_feasibility as sf
    from simulation.robot_testing import sionna_robot_experiment as rt
    tag = "_".join(f"{c / 1e9:.3f}" for c in carriers)
    out = out_dir / f"{room['name']}_{tag}.npz"
    if out.is_file():
        return room["name"], "exists"
    t0 = perf_counter()
    win = sim.load_window(room["area"], room["window"])
    walls, furniture = sim.scene_boxes(win)
    scen = [s for s in sf.scenarios(room) if scen_filter is None or s["kind"] in scen_filter]
    n_obs = len(sf.OBS_T0)
    cfr = np.zeros((len(scen), n_obs, len(carriers), sf.OBS_N, sim.SUBCARRIERS), np.complex64)
    stops = [np.array(s) for s in room["stops"]]
    out_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="cplx_", dir=out_dir) as md:
        scene, movers = sim.build_scene(rt, Path(md), win, walls, furniture, with_human=1, wall_material=room["wall_material"])
        tx = rt.Transmitter(name="tx", position=[0.0, 0.0, sim.TX_HEIGHT])
        rx = rt.Receiver(name="rx", position=[float(stops[1][0]), float(stops[1][1]), sim.RX_HEIGHT])
        scene.add(tx)
        scene.add(rx)
        body, zb = movers[sim.human_names(1)[0]]
        robot, zr = movers["robot"]
        far = win.origin + win.size / 2 + np.array([sim.AWAY, 0.0])
        solver = rt.PathSolver(deterministic=True)
        freqs = rt.subcarrier_frequencies(sim.SUBCARRIERS, sim.SPACING_HZ)
        for i, sc in enumerate(scen):
            srng = np.random.default_rng([room["seed"], i, 7])
            txy = room["tx"][sc["tx_key"]]
            tx.position = [float(txy[0]), float(txy[1]), sim.TX_HEIGHT]
            base = None if sc["person"] is None else np.array(sc["person"], float)
            micro = sim.micro_motion(60 * 100, srng, 0.01)
            for o, (t_start, st) in enumerate(zip(sf.OBS_T0, sf.OBS_STOP)):
                p = stops[st]
                robot.position = [float(p[0]), float(p[1]), zr]
                rx.position = [float(p[0]), float(p[1]), sim.RX_HEIGHT]
                for ci, fc in enumerate(carriers):
                    scene.frequency = float(fc)
                    for j in range(0, sf.OBS_N, 50):
                        if base is None:
                            body.position, body.velocity = [float(far[0]), float(far[1]), zb], [0.0, 0.0, 0.0]
                        else:
                            k = t_start * 100 + j
                            h = base + micro[k]
                            v = (micro[k + 10] - micro[k]) / 0.1
                            body.position = [float(h[0]), float(h[1]), zb]
                            body.velocity = [float(v[0]), float(v[1]), 0.0]
                        paths = solver(scene=scene, max_depth=5, samples_per_src=rays, los=True, specular_reflection=True,
                                       diffuse_reflection=False, refraction=True, seed=1)
                        cfr[i, o, ci, j:j + 50] = paths.cfr(frequencies=freqs, sampling_frequency=100, num_time_steps=50,
                                                            out_type="numpy")[0, 0, 0, 0]
            print(f"  {room['name']} scenario {i + 1}/{len(scen)} ({perf_counter() - t0:.0f}s)", flush=True)
    np.savez_compressed(out, cfr=cfr, carriers=np.array(carriers), version="sim_v1",
                        meta=json.dumps(dict(room=room, scenarios=scen)))
    return room["name"], f"ok ({perf_counter() - t0:.0f}s)"


def render(args):
    rooms = json.loads(PLAN.read_text())["dev"]                    # development rooms only
    a, b = (int(x) for x in args.rooms.split("-"))
    carriers = [float(c) for c in args.carriers.split(",")]
    for r in rooms[a:b + 1]:
        print(*render_room(r, carriers, rays=args.rays,
                           scen_filter=None if not args.matched_only else ("matched", "empty")), flush=True)


# =========================================================================== ESP32 impairments (augmentation)
def esp32_impair(cfr, rng, target_mag=None, slope_sd=None, gain_jitter=None, step_rate=0.02, loss=0.005, snr_db=None):
    """Clean complex CFR [T, 52] -> what an ESP32 would report (complex, integer I/Q). Statistics from real data."""
    target_mag = target_mag or IMP.get("median_iq_magnitude", 13.3)
    slope_sd = slope_sd or IMP.get("phase_slope_sd_rad_per_sc", 0.0037)
    gain_jitter = gain_jitter or IMP.get("packet_log_gain_jitter_sd", 0.063)
    h = np.asarray(cfr, np.complex128).copy()
    n = len(h)
    snr_db = snr_db if snr_db is not None else rng.uniform(15, 30)
    p = np.mean(np.abs(h) ** 2)
    h += np.sqrt(p / 10 ** (snr_db / 10) / 2) * (rng.normal(size=h.shape) + 1j * rng.normal(size=h.shape))
    k = np.arange(h.shape[1]) - h.shape[1] / 2
    phase = rng.uniform(0, 2 * np.pi, (n, 1)) + rng.normal(0, slope_sd, (n, 1)) * k[None]
    h *= np.exp(1j * phase)
    # AGC: scale every packet to the target magnitude, with jitter and occasional steps
    g = target_mag / (np.median(np.abs(h), axis=1, keepdims=True) + 1e-12)
    steps = np.cumsum(rng.random(n) < step_rate * rng.random())
    g *= np.exp(rng.normal(0, gain_jitter, (n, 1)) + rng.normal(0, 0.1, steps.max() + 1)[steps][:, None])
    h *= g
    h = np.round(h.real) + 1j * np.round(h.imag)                  # ESP32 reports integers
    keep = rng.random(n) >= loss
    keep[0] = True
    h = h[np.maximum.accumulate(np.where(keep, np.arange(n), 0))]
    return h.astype(np.complex64)


# =========================================================================== evaluation (learned encoders)
def stop_frame(room):
    import spatial_feasibility as sf
    c, u = np.array(room["c"]), np.array(room["u"])
    return sf.frame(c, u)


def build_samples(files, carrier_index=0, rng=None):
    """Matched scenarios -> dict of arrays: obs [N, 5, 1000, 52] complex (impaired), label, room, geo [N, 4],
    map features [N, M] (online LiDAR map, as spatial_feasibility)."""
    import spatial_feasibility as sf
    rng = rng or np.random.default_rng(0)
    obs, y, room_of, geo, kind = [], [], [], [], []
    for f in files:
        d = np.load(f, allow_pickle=True)
        meta = json.loads(str(d["meta"]))
        room = meta["room"]
        to = stop_frame(room)
        for i, sc in enumerate(meta["scenarios"]):
            if sc["kind"] != "matched":
                continue
            obs.append(np.stack([esp32_impair(d["cfr"][i, o, carrier_index], rng) for o in range(d["cfr"].shape[1])]))
            y.append(sc["label"])
            room_of.append(room["name"])
            txy = np.array(room["tx"][sc["tx_key"]])
            geo.append(np.r_[to(txy), np.linalg.norm(txy - np.array(room["c"])), room["spacing"]])
            kind.append(sc["tx_key"])
    return dict(obs=np.stack(obs), y=np.array(y), room=np.array(room_of), geo=np.array(geo, np.float32),
                tx_key=np.array(kind))


CONFIGS = {   # name: (observation indices, representation). EVERY config: 3 tokens x 200 packets = 600 packets (13 Dec fix:
              # one-stop configs used to see 200 packets, three-stop 600); one-stop = 3 different windows of the same 10 s.
    "3 one-stop amplitude": ((1, 1, 1), "A"), "4 one-stop raw I/Q": ((1, 1, 1), "D"), "5 one-stop subcarrier attention": ((1, 1, 1), "C"),
    "6 three-stop amplitude": ((0, 1, 2), "A"), "7 three-stop complex": ((0, 1, 2), "C"),
    "8 three-stop amplitude + complex": ((0, 1, 2), "E"), "9 three at c, amplitude + complex": ((3, 1, 4), "E"),
}


class StopModel:
    """Shared per-observation encoder (complex_csi_net, 2 s crops of the 10 s observation, averaged over crops) +
    learned fusion over stops with the route-frame geometry; one left / right logit."""

    def __init__(self, rep, n_stops):
        import torch
        from torch import nn

        from models.complex_csi_net import build
        self.torch, self.nn = torch, nn
        self.enc = build(rep, 4, 200)
        d = 128 if rep in ("A", "A+") else (48 if rep == "C" else (96 if rep == "E" else 128))
        self.fuse = nn.Sequential(nn.Linear(n_stops * d + 4, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))

    def parameters(self):
        return list(self.enc.parameters()) + list(self.fuse.parameters())

    def train(self, flag=True):                 # 13 Dec fix: BatchNorm / Dropout must be switched for evaluation
        self.enc.train(flag)
        self.fuse.train(flag)
        return self

    def eval(self):
        return self.train(False)

    def logits(self, iq_stops, geo):          # iq_stops [B, S, 200, 52, 2]
        b, s = iq_stops.shape[:2]
        e = self.enc.encode(iq_stops.reshape(b * s, *iq_stops.shape[2:])).reshape(b, -1)
        return self.fuse(self.torch.cat([e, geo], -1)).squeeze(-1)


SEG = ((0, 333), (333, 666), (666, 1000))


def crops(obs, idx, rng, n=1, train=True):
    """[n, N, S, 200, 52, 2] float I/Q crops (2 s). 13 Dec fix (2nd review): token j draws ONLY from segment j of its
    observation (0-333 / 333-666 / 666-1000 packets), so every decision - all n test views together - uses at most
    3 x 333 = 999 distinct packets in EVERY configuration (one or three positions); listening time per decision is 10 s
    in all configurations (the three-position ones add driving time between stops, reported separately)."""
    o = obs[:, list(idx)]
    S = len(idx)
    out = []
    for k in range(n):
        st = [(rng.integers(SEG[j][0], SEG[j][1] - 200 + 1) if train else SEG[j][0] + (33 * k) % 134) for j in range(S)]
        out.append(np.stack([o[:, j, st[j]:st[j] + 200] for j in range(S)], 1))
    x = np.stack(out, 0) / IMP.get("median_iq_magnitude", 13.3)
    return np.stack([x.real, x.imag], -1).astype(np.float32)          # [n, N, S, 200, 52, 2]


def fold_units(rooms, unit):
    """room -> independent unit: 'group' = development windows overlapping > 10 % merged (primary); 'building' = S3DIS
    area (building-held-out, secondary)."""
    plan = json.loads(PLAN.read_text())
    if unit == "building":
        area = {r["name"]: r["area"] for r in plan["dev"]}
        return {r: area[r] for r in rooms}
    from models.accumulator_feasibility import groups_of
    return groups_of([{"room": r} for r in rooms])


def evaluate(args):
    import torch
    torch.set_num_threads(2)
    files = sorted(OUT_DIR.glob("dev_*_2.462.npz"))
    if not files:
        raise SystemExit("no rendered development rooms yet (render on a free GPU first)")
    data = build_samples(files)
    rooms = np.unique(data["room"])
    plan_rooms = {r["name"]: r for r in json.loads(PLAN.read_text())["dev"]}
    drive_s = float(np.mean([2 * plan_rooms[r]["spacing"] / 0.4 for r in rooms]))
    res = dict(rooms=len(rooms), samples=int(len(data["y"])), configs={},
               budget=dict(distinct_packets_per_decision=999, listening_s_per_decision=10.0,
                           elapsed_mission_s_one_position=10.0, elapsed_mission_s_three_positions=round(10.0 + drive_s, 1),
                           note="three-position configs listen 3.33 s at each of three stops; the robot drives between them"))
    from models.complex_csi_net import INVARIANT, nuisance
    # 1 (map only) is 50% by construction here: the map, route and Tx are identical within each matched pair.
    configs = dict(CONFIGS, **{"2 three-stop complex, SHUFFLED labels (control)": ((0, 1, 2), "C")})
    for unit in ("group", "building"):                     # 13 Dec fix: overlapping windows never split across folds
        umap = fold_units(rooms, unit)
        U = np.array([umap[r] for r in data["room"]])
        units = sorted(set(U))
        res["configs_" + unit] = {}
        for name, (idx, rep) in configs.items():
            shuffled = "SHUFFLED" in name
            rng = np.random.default_rng(0)
            correct = np.zeros(len(data["y"]), bool)
            for fi, held in enumerate(units):
                tr, te = U != held, U == held
                y_tr = data["y"].copy()
                if shuffled:
                    y_tr[tr] = rng.permutation(y_tr[tr])
                torch.manual_seed(1000 + fi)                   # reproducible initialisation per fold
                m = StopModel(rep, len(idx))
                opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-3)
                for ep in range(args.epochs):
                    m.train()
                    for b0 in range(0, tr.sum(), 32):
                        sel = np.flatnonzero(tr)[rng.permutation(tr.sum())][b0:b0 + 32]
                        x = torch.from_numpy(crops(data["obs"][sel], idx, rng)[0])
                        if rep in INVARIANT:
                            x = torch.stack([nuisance(x[:, s]) for s in range(x.shape[1])], 1)
                        l = torch.nn.functional.binary_cross_entropy_with_logits(
                            m.logits(x, torch.from_numpy(data["geo"][sel])), torch.from_numpy(y_tr[sel].astype(np.float32)))
                        opt.zero_grad()
                        l.backward()
                        opt.step()
                m.eval()
                with torch.no_grad():
                    xs = torch.from_numpy(crops(data["obs"][te], idx, rng, n=5, train=False))
                    lg = torch.stack([m.logits(xs[k], torch.from_numpy(data["geo"][te])) for k in range(len(xs))]).mean(0)
                correct[te] = (lg.numpy() > 0) == data["y"][te].astype(bool)
            per_unit = {u: float(correct[U == u].mean()) for u in units}
            res["configs_" + unit][name] = dict(accuracy=float(correct.mean()), per_room=per_unit, units=len(units))
            print(unit, name, round(float(correct.mean()), 3), flush=True)
        res["paired_bootstrap_" + unit] = paired_rooms(res["configs_" + unit])
    res["configs"] = res["configs_group"]                     # primary
    (RES / "sim_controlled_dev.json").write_text(json.dumps(res, indent=1) + "\n")


def paired_rooms(cfg, n=2000):
    """Paired differences of per-room accuracy (rooms = independent environments), 95% bootstrap over rooms."""
    rng = np.random.default_rng(0)
    pairs = [("7 three-stop complex", "6 three-stop amplitude"),
             ("7 three-stop complex", "2 three-stop complex, SHUFFLED labels (control)"),
             ("8 three-stop amplitude + complex", "9 three at c, amplitude + complex"),
             ("5 one-stop subcarrier attention", "3 one-stop amplitude")]
    out = {}
    for a, b in pairs:
        if a in cfg and b in cfg:
            rooms = sorted(cfg[a]["per_room"])
            d = np.array([cfg[a]["per_room"][r] - cfg[b]["per_room"][r] for r in rooms])
            bs = [rng.choice(d, len(d)).mean() for _ in range(n)]
            out[f"{a} - {b}"] = dict(diff=round(float(d.mean()), 4),
                                     ci95=[round(float(np.quantile(bs, q)), 4) for q in (0.025, 0.975)])
    return out


def smoke(args):
    """CPU only: impairments on a synthetic CFR; StopModel shapes for every configuration."""
    import torch
    rng = np.random.default_rng(0)
    clean = (np.exp(1j * np.linspace(0, 6, 52))[None] * (1 + 0.05 * np.sin(np.arange(1000) / 30))[:, None]) * 1e-4
    h = esp32_impair(clean, rng)
    print("impaired: dtype", h.dtype, "median |I/Q|", round(float(np.median(np.abs(h))), 2), "integer", bool(np.all(h.real == np.round(h.real))))
    obs = np.stack([np.stack([esp32_impair(clean, rng) for _ in range(5)]) for _ in range(4)])
    for name, (idx, rep) in CONFIGS.items():
        m = StopModel(rep, len(idx))
        x = torch.from_numpy(crops(obs, idx, rng)[0])
        print(name, tuple(m.logits(x, torch.zeros(4, 4)).shape))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("render", "evaluate", "smoke"))
    ap.add_argument("--rooms", default="0-11")
    ap.add_argument("--carriers", default="2.462e9")
    ap.add_argument("--rays", type=int, default=200000)
    ap.add_argument("--matched-only", action="store_true")
    ap.add_argument("--epochs", type=int, default=8)
    args = ap.parse_args()
    os.chdir(ROOT)
    {"render": render, "evaluate": evaluate, "smoke": smoke}[args.mode](args)


if __name__ == "__main__":
    main()

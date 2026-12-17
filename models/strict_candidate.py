"""Compliance ablation: detour-free, teacher-free candidates (13 Dec 2026). PREPARED ONLY - nothing here has been run as a
training campaign; plan and rules: slam_out/strict/plan.md, slam_out/strict/rules.txt. Nothing is installed.

Variants (all evaluated with models/strict_eval.py on never-seen / long-unseen wall-occluded people):
  V0  newer architecture as is: Wi-Fi detour head (geometry-derived label) + tracking nets reading detour_plane
  V1  no detour head: Wi-Fi trained WITHOUT the detour loss; its detour output fixed at ~0 (weights 0, bias -20)
  V2  no detour_plane: tracking nets read the 11 stored grid planes only (as the installed v4 nets do)
  V3  STRICT = V1 + V2, and every network starts from RANDOM weights (no transfer from wt_s1 / v4 / v5e, which were
      all trained with the detour value in their inputs or losses); new Wi-Fi caches (new checkpoint name); no
      mathematical teacher anywhere
  V4  STRICT + learned spatial heatmap: the Wi-Fi network predicts where the person is around the robot (12 bearing
      sectors x 6 range rings in a frame given by the KNOWN robot -> Tx direction, plus "nobody"), supervised only by
      ground-truth human coordinates. Replaces the detour auxiliary task.

Inherited detour information that V3 / V4 remove (audited 13 Dec):
  * Wi-Fi checkpoints v4 / v5e: detour head + embedding trained jointly with the detour loss
  * Wi-Fi vector slot 2 (= detour / 2.5) read by the presence / localization nets of v4 (grid 11 planes + 14 values)
  * transfer() initialisation from slam_out/wt_s1 single-person nets (their 12-value input held the detour slot)
  * cached Wi-Fi vectors D:/kiroshi_cache/**/vec_*_<wifi tag>.npz (376 in mp_det2) and fusion feature caches
  * the two-window candidate initialised from v5e

    python -m models.strict_candidate audit <wifi.pt> [presence.pt localization.pt]      (CPU)
    python -m models.strict_candidate wifi --variant V3 --out slam_out/strict/wifi_V3.pt  (GPU, NOT launched)
    python -m models.strict_candidate tracking --kind presence --variant V3 --wifi slam_out/strict/wifi_V3.pt \
        --out slam_out/strict/presence_V3.pt                                              (GPU, NOT launched)
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from models import csi_presence_free as cf

VARIANTS = {
    "V0": dict(detour_head=True, detour_plane=True, init="previous", heatmap=False),
    "V1": dict(detour_head=False, detour_plane=True, init="previous", heatmap=False),
    "V2": dict(detour_head=True, detour_plane=False, init="previous", heatmap=False),
    "V3": dict(detour_head=False, detour_plane=False, init="random", heatmap=False),
    "V4": dict(detour_head=False, detour_plane=False, init="random", heatmap=True),
}
SECTORS, RINGS = 12, np.array([0.0, 1.0, 2.0, 3.0, 4.5, 6.0, np.inf])
N_HEAT = SECTORS * (len(RINGS) - 1) + 1                   # + "nobody"


# =========================================================================== Wi-Fi network
class HeatCsiNet(cf.CsiPresenceNet):
    """The v3 encoder with an extra head: where is the person around the robot (position labels only)."""

    def __init__(self, width=96):
        super().__init__(width=width)
        self.heat = nn.Sequential(nn.Linear(cf.EMB + 3 * width + 2 * 32 + 32 * 4, 128), nn.ReLU(), nn.Linear(128, N_HEAT))

    def forward_all(self, bands, spec):
        h = self.conv(bands)
        s = self.spec(spec)
        coarse = nn.functional.adaptive_avg_pool1d(s, 4).flatten(1)
        feat = torch.cat([h.mean(-1), h.amax(-1), h.std(-1), s.mean(-1), s.amax(-1), coarse], -1)
        e = self.emb(feat)
        o = self.out(e)
        return o[:, 0], e, self.heat(torch.cat([e, feat], -1))


def heat_label(person_xy, robot_xy, tx_xy):
    """Ground-truth position -> heatmap cell index (frame: robot at the origin, x-axis towards the KNOWN Tx).
    A coordinate change of known positions plus binning of the label - no physics model."""
    if person_xy is None:
        return N_HEAT - 1
    u = np.asarray(tx_xy, float) - robot_xy
    ang0 = np.arctan2(u[1], u[0])
    d = np.asarray(person_xy, float) - robot_xy
    a = (np.arctan2(d[1], d[0]) - ang0) % (2 * np.pi)
    sector = int(a // (2 * np.pi / SECTORS)) % SECTORS
    ring = int(np.searchsorted(RINGS, np.hypot(*d), side="right") - 1)
    return sector * (len(RINGS) - 1) + min(ring, len(RINGS) - 2)


def heat_windows(names):
    """Simulated windows with the heatmap label (single-person missions; the nearest present person otherwise)."""
    from models.tracking_common import DATA
    ws, labels = cf.Windows(), []
    for name in names:
        path = DATA / f"{name}.npz"
        if not path.is_file():
            continue
        with np.load(path) as z:
            sense, present, xy, stops, tx = z["sense_csi"], z["sense_human_present"], z["sense_human_xy"], z["stop_patrol_pose"], z["tx"][:2]
            sense_len = z["sense_len"] if "sense_len" in z.files else np.full(len(sense), sense.shape[1])
        for s in range(len(sense)):
            k = ws.add_stream(sense[s, :int(sense_len[s])])
            rx = stops[s][:2]
            for end in range(cf.WINDOW, int(sense_len[s]) + 1, cf.HOP):
                lab = present[s, end - cf.WINDOW:end]
                if (lab != lab[-1]).any():
                    continue
                ws.add(k, end, lab[-1], np.nan, name)
                labels.append(heat_label(xy[s, end - 1] if lab[-1] else None, rx, tx))
    ws = ws.finish()
    return ws, np.array(labels)


def finalize_no_detour(state):
    """Detour output fixed at ~0 for every input: softplus(-20) ~ 2e-9 (so features_of() passes a constant)."""
    state = {k: v.clone() for k, v in state.items()}
    state["out.weight"][1].zero_()
    state["out.bias"][1] = -20.0
    return state


def train_wifi(args):
    """The v5e recipe (same data, devices, ESP32 effects, bad-Wi-Fi share via KIROSHI_BAD_WIFI), RANDOM init, with the
    detour loss only for detour_head variants and the heatmap loss for V4. Saved in the ReferenceFreeCSI format."""
    from models.csi_datasets import csi_layout
    from models.tracking_common import TRAIN, VALIDATION
    v = VARIANTS[args.variant]
    torch.manual_seed(11)
    rng = np.random.default_rng(11)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extra_tr, extra_va = [], []
    for f in ("slam_out/multi_missions.json", "slam_out/step2_missions.json"):
        jobs = json.loads(Path(f).read_text())
        extra_tr += [j["name"] for j in jobs if j["role"] == "train"]
        extra_va += [j["name"] for j in jobs if j["role"] == "validation"]
    sim, sim_val = cf.mission_windows(TRAIN + extra_tr), cf.mission_windows(VALIDATION + extra_va)
    real = cf.merge(cf.windows_3do("train", stride=25), cf.windows_haloc(["0", "1", "2", "3"], stride=50))
    real_val = cf.merge(cf.windows_3do("val", stride=100), cf.windows_haloc(["4"], stride=200))
    heat_ws, heat_y = heat_windows(TRAIN + extra_tr) if v["heatmap"] else (None, None)
    net = (HeatCsiNet if v["heatmap"] else cf.CsiPresenceNet)(width=args.width).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=args.epochs * args.steps)
    pos_sim, pos_real = (~sim.y).sum() / max(1, sim.y.sum()), (~real.y).sum() / max(1, real.y.sum())
    half, best = args.batch // 2, None
    for epoch in range(args.epochs):
        net.train()
        for _ in range(args.steps):
            a, b = rng.integers(0, len(sim), half), rng.integers(0, len(real), args.batch - half)
            ba, sa, ya, da = cf.tensors(sim, a, rng, 1.0, cf.DEVICE_SHARE)
            bb, sb, yb, _ = cf.tensors(real, b, rng, 0.4, cf.DEVICE_SHARE)
            logit, _, d = net(torch.cat([ba, bb]).to(dev), torch.cat([sa, sb]).to(dev))
            y = torch.cat([ya, yb]).to(dev)
            w = torch.cat([torch.where(ya > 0, float(pos_sim), 1.0), torch.where(yb > 0, float(pos_real), 1.0)]).to(dev)
            loss = (nn.functional.binary_cross_entropy_with_logits(logit, y, reduction="none") * w).mean() / w.mean()
            m = torch.isfinite(da).to(dev)
            if v["detour_head"] and m.any():
                loss = loss + 0.5 * nn.functional.smooth_l1_loss(d[:half][m], torch.log1p(da.to(dev)[m]), beta=0.2)
            if v["heatmap"]:
                k = rng.integers(0, len(heat_ws), half)
                bh, sh, _y, _d = cf.tensors(heat_ws, k, rng, 1.0, cf.DEVICE_SHARE)
                _l, _e, hl = net.forward_all(bh.to(dev), sh.to(dev))
                loss = loss + 0.5 * nn.functional.cross_entropy(hl, torch.from_numpy(heat_y[k]).to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        ps, _ = cf.predict(net, sim_val, dev)
        pr, _ = cf.predict(net, real_val, dev)
        pd, _ = cf.predict(net, sim_val, dev, device_kind="any", seed=epoch)
        score = min(cf.best_f1(ps, sim_val), cf.best_f1(pr, real_val), cf.best_f1(pd, sim_val))
        print(f"  epoch {epoch + 1} loss {loss.item():.3f} validation worst F1 {score:.3f}", flush=True)
        if best is None or score > best[0]:
            best = (score, {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}, epoch + 1)
    state = best[1]
    base = {k: t for k, t in state.items() if not k.startswith("heat.")}
    if not v["detour_head"]:
        base = finalize_no_detour(base)
    net.load_state_dict(state)
    ps, _ = cf.predict(net, sim_val, dev)
    pd, _ = cf.predict(net, sim_val, dev, device_kind="any", seed=99)
    prob, y, det = np.r_[ps, pd], np.r_[sim_val.y, sim_val.y], np.r_[sim_val.detour, sim_val.detour]
    grid = np.round(np.arange(0.05, 0.99, 0.01), 2)
    rows = [cf.scores(prob, y, det, th) for th in grid]
    ok = [i for i, r in enumerate(rows) if r["false_alarm_when_nobody"] <= 0.05]
    th = float(grid[max(ok, key=lambda i: rows[i]["recall"])] if ok else grid[-1])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(kind=cf.KIND, width=args.width, weights=base, threshold=th, best_epoch=best[2], csi_layout=csi_layout(),
                    strict=dict(variant=args.variant, **v), init="random",
                    heat_weights={k[5:]: t for k, t in state.items() if k.startswith("heat.")} if v["heatmap"] else None),
               args.out)
    print("saved", args.out, "threshold", th, flush=True)


# =========================================================================== tracking networks
def train_tracking(args):
    """multi_person_nets.train_net with the variant's grid planes (12 with detour_plane, 11 without) and init
    (random for V3 / V4: no transfer). The Wi-Fi network is chosen with KIROSHI_MP_CSI (new caches per checkpoint)."""
    os.environ["KIROSHI_MP_CSI"] = str(args.wifi)
    from models import multi_person_nets as mp
    v = VARIANTS[args.variant]
    grid_ch = 12 if v["detour_plane"] else 11
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_set = mp.load_set("train", devices=0.35)
    val_all = mp.load_set("validation", devices=0.35)
    val = [val_all[i] for i in sorted(np.random.default_rng(1).permutation(len(val_all))[:args.val_missions])]
    net = (mp.PresenceMP if args.kind == "presence" else mp.LocalizationMP)(args.width, grid_ch)
    if v["init"] != "random":
        print("transfer:", mp.transfer(net, mp.INIT_FROM / ("human_presence_net.pt" if args.kind == "presence"
                                                           else "human_localization_net.pt")), flush=True)
    net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.1)
    best, t0 = None, time.time()
    for step in range(args.steps):
        net.train()
        g, vv, cells, offs, stat, disp, dvalid, joint = (x.to(dev) for x in mp.sample_batch(train_set, rng, args.batch, args.length))
        o, _ = net(g, vv)
        loss = mp.presence_loss(o, joint) if args.kind == "presence" else mp.localization_loss(*o, cells, offs, stat, disp, dvalid)[0]
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sched.step()
        if step % args.eval_every == 0 or step == args.steps - 1:
            net.eval()
            q = mp.quick_validate(args.kind, net, val, dev)
            if best is None or q["score"] > best[0]:
                best = (q["score"], step)
                torch.save(dict(kind=f"{args.kind}_mp_v1", width=args.width, grid_ch=grid_ch, weights=net.state_dict(),
                                step=step, validation={k: float(x) for k, x in q.items()},
                                init=v["init"], wifi=str(args.wifi), strict=dict(variant=args.variant, **v)), args.out)
            print(f"  step {step} loss {loss.item():.4f} validation {json.dumps({k: round(float(x), 4) for k, x in q.items()})} "
                  f"({time.time() - t0:.0f} s)", flush=True)


# =========================================================================== audit (CPU)
def audit(args):
    """Lineage of a candidate: init, grid planes, whether the Wi-Fi detour output is constant, cache tags."""
    out = {}
    w = torch.load(args.paths[0], map_location="cpu", weights_only=False)
    net = cf.ReferenceFreeCSI(args.paths[0])
    rng = np.random.default_rng(0)
    wins = [np.abs(1 + 0.05 * rng.normal(size=(400, 52))) * rng.uniform(0.5, 2) for _ in range(64)]
    _p, feat = net.batch(wins)
    out["wifi"] = dict(path=args.paths[0], strict=w.get("strict"), init=w.get("init", "previous (not recorded)"),
                       detour_feature_range=[round(float(feat[:, 0].min()), 6), round(float(feat[:, 0].max()), 6)],
                       detour_feature_constant=bool(np.ptp(feat[:, 0]) < 1e-6), csi_layout=w.get("csi_layout", "legacy"),
                       wifi_cache_tag=Path(args.paths[0]).stem)
    for p in args.paths[1:]:
        c = torch.load(p, map_location="cpu", weights_only=False)
        out[p] = dict(grid_ch=int(c.get("grid_ch", 11)), reads_detour_plane=int(c.get("grid_ch", 11)) >= 12,
                      init=str(c.get("init")), strict=c.get("strict"),
                      reads_wifi_detour_slot=True,
                      note="every presence / localization net reads the 14-value vector; slot 2 is the Wi-Fi detour "
                           "feature unless the Wi-Fi checkpoint makes it constant")
    print(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("audit", "wifi", "tracking"))
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--variant", default="V3", choices=sorted(VARIANTS))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--wifi", type=Path)
    ap.add_argument("--kind", choices=("presence", "localization"), default="presence")
    ap.add_argument("--width", type=int, default=96)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--length", type=int, default=96)
    ap.add_argument("--eval-every", type=int, default=300)
    ap.add_argument("--val-missions", type=int, default=8)
    args = ap.parse_args()
    if args.mode == "tracking":
        args.width = 32 if args.width == 96 else args.width
        args.steps = 3000 if args.steps == 120 else args.steps
        args.batch = 4 if args.batch == 256 else args.batch
    {"audit": audit, "wifi": train_wifi, "tracking": train_tracking}[args.mode](args)


if __name__ == "__main__":
    main()

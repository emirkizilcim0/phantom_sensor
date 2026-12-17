"""Can one Wi-Fi link tell HOW FAR from the link a hidden person is? (10 December 2026)

Localization of people the LiDAR never saw has to come from Wi-Fi. The installed Wi-Fi network (v4) has a
"distance from the link" output (the person's detour: Tx -> person -> robot minus Tx -> robot), but it was a side
task (half weight, checkpoint chosen on presence only) and its median error is about 3 m. This trains the same
network architecture for distance ONLY, on the same simulated robot stops (Sionna) with the same ESP32 effects and
devices, and compares it with two references on the validation stops:

  * guessing the typical training distance every time (what "no information" gives),
  * the installed v4 network's distance output.

If the dedicated network is clearly better, especially for people within a few metres (a small room), the signal
carries distance and it is worth building localization on it; if not, one link cannot say where.

    python -m models.wifi_distance            # -> slam_out/wifi_distance/probe.json
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from models.csi_presence_free import DEVICE_SHARE, CsiPresenceNet, mission_windows, predict, tensors

OUT = Path("slam_out/wifi_distance")
BINS = [(0, 1), (1, 2), (2, 4), (4, 8), (8, 1e9)]


def person_only(ws):
    keep = np.flatnonzero(ws.y & np.isfinite(ws.detour))
    return keep


def report(pred, truth):
    err = np.abs(pred - truth)
    out = dict(median_error_m=round(float(np.median(err)), 3), within_1m=round(float(np.mean(err <= 1)), 3))
    for a, b in BINS:
        m = (truth >= a) & (truth < b)
        if m.any():
            out[f"true {a}-{b if b < 1e9 else 'inf'} m"] = dict(share=round(float(m.mean()), 3),
                                                              median_error_m=round(float(np.median(err[m])), 3))
    small = truth < 4
    out["true < 4 m (small room)"] = dict(median_error_m=round(float(np.median(err[small])), 3),
                                          near_far_right=round(float(np.mean((pred[small] < 1.5) == (truth[small] < 1.5))), 3))
    return out


def main():
    from models.tracking_common import TRAIN, VALIDATION
    torch.manual_seed(3)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    jobs = json.loads(Path("slam_out/multi_missions.json").read_text())
    tr = mission_windows(TRAIN + [j["name"] for j in jobs if j["role"] == "train"], empty_refs=False)
    va = mission_windows(VALIDATION + [j["name"] for j in jobs if j["role"] == "validation"], empty_refs=False)
    itr, iva = person_only(tr), person_only(va)
    truth = va.detour[iva]
    print(f"person windows: {len(itr)} training, {len(iva)} validation; typical distance {np.median(tr.detour[itr]):.1f} m "
          f"({time.time() - t0:.0f} s)", flush=True)
    res = {"guess the typical distance": report(np.full(len(iva), np.median(tr.detour[itr])), truth)}
    from models.csi_presence_free import ReferenceFreeCSI
    inst = ReferenceFreeCSI(Path("slam_out/csi_presence_free_v4.pt"))
    _, d_inst = predict(inst.net.to(device), va, device)
    res["installed v4 distance output"] = report(d_inst[iva], truth)
    print(json.dumps(res, indent=1), flush=True)

    net = CsiPresenceNet(width=96).to(device)
    epochs, steps, batch = int(os.environ.get("PROBE_EPOCHS", 10)), 120, 256
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=epochs * steps)
    from concurrent.futures import ThreadPoolExecutor
    pool, seeds = ThreadPoolExecutor(4), iter(range(10 ** 9))

    def make_batch(seed):
        r = np.random.default_rng(seed)
        return tensors(tr, itr[r.integers(0, len(itr), batch)], r, 1.0, DEVICE_SHARE)

    queue = [pool.submit(make_batch, next(seeds)) for _ in range(6)]
    best = None
    for ep in range(epochs):
        net.train()
        for _ in range(steps):
            b, s, _, d = queue.pop(0).result()
            queue.append(pool.submit(make_batch, next(seeds)))
            gain = torch.empty(batch, 1, 1, device=device).uniform_(0.8, 1.25)
            _, _, pd = net(b.to(device) * gain, s.to(device))
            loss = nn.functional.smooth_l1_loss(pd, torch.log1p(d.to(device)), beta=0.2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        _, dv = predict(net, va, device)
        r = report(dv[iva], truth)
        print(f"  epoch {ep + 1:2d} loss {loss.item():.3f}  validation median error {r['median_error_m']} m, "
              f"small room {r['true < 4 m (small room)']}  ({time.time() - t0:.0f} s)", flush=True)
        if best is None or r["median_error_m"] < best[0]["median_error_m"]:
            best = (r, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, ep + 1)
    res["dedicated distance network"] = dict(best[0], epoch=best[2])
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(dict(kind="wifi_distance_probe", width=96, weights=best[1], epoch=best[2]), OUT / "probe.pt")
    (OUT / "probe.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()

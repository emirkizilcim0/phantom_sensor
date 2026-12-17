"""2-D learnability control: bounded GPU training and evaluation (protocol: learnability_2d/PROTOCOL.md).
New ledger learnability_2d/GPU_LEDGER.jsonl, hard cap 600 s (asserted after imports), watchdog.
    python simulation/v6next/learn2d_run.py"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
import torch  # noqa: E402
import learn2d as T  # noqa: E402
import gpu_budget as GB  # noqa: E402
import gpub_lib  # noqa: E402,F401  (imports may touch GB globals; reset below)

GB.LEDGER = T.OUT / "GPU_LEDGER.jsonl"
GB.HEART = T.OUT / ".heartbeat.json"
GB.CAP_S = 600.0
GB.PHASE_CAP_S = None
assert GB.CAP_S == 600.0 and GB.PHASE_CAP_S is None and GB.LEDGER.name == "GPU_LEDGER.jsonl"
DEV = "cuda"
BATCH = 64
CK = Path("D:/kiroshi_cache/v6_next/learn2d/ckpt")


def rows_for(part, n, seed):
    rng = np.random.default_rng(seed)
    bg = np.load(T.CACHE / f"bg_{part}.npz")
    N = len(bg["room"])
    sel = rng.permutation(N)[:n] if n <= N else rng.integers(0, N, n)
    return dict(bg=sel, xy=rng.uniform(-5, 5, (n, 2)), ph=rng.uniform(0, 2 * np.pi, (n, 3)), snr=rng.uniform(15, 30, n),
                room=bg["room"][sel], seed=seed)


def batches(H, R, kind="new", xy=None, bs=BATCH):
    """Deterministic processed inputs: batch b uses generator seed R['seed'] * 1000 + b."""
    xy = R["xy"] if xy is None else xy
    for b, k in enumerate(range(0, len(R["bg"]), bs)):
        s = slice(k, k + bs)
        g = torch.Generator(device=DEV).manual_seed(int(R["seed"]) * 1000 + b)
        yield T.process(H[torch.as_tensor(R["bg"][s], device=DEV)], torch.as_tensor(xy[s], device=DEV),
                        torch.as_tensor(R["ph"][s], device=DEV), kind, torch.as_tensor(R["snr"][s], device=DEV), g)


@torch.no_grad()
def predict(net, H, R, kind="new", xy=None):
    net.eval()
    return np.concatenate([net(x.float()).cpu().numpy() for x in batches(H, R, kind, xy)])


def train(name, Htr, Hva, VR, steps, bud, t_budget):
    torch.manual_seed(0)
    net = T.build(name).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.15)
    rng = np.random.default_rng(1234)
    gen = torch.Generator(device=DEV).manual_seed(4321)
    ck = CK / name; ck.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=net.state_dict()), ck / "init.pt")
    curves, best, t0 = [], 1e9, time.time()
    every = max(1, steps // 8)
    for step in range(1, steps + 1):
        net.train()
        sel = torch.as_tensor(rng.integers(0, len(Htr), BATCH), device=DEV)
        xy = torch.as_tensor(rng.uniform(-5, 5, (BATCH, 2)), device=DEV)
        ph = torch.as_tensor(rng.uniform(0, 2 * np.pi, (BATCH, 3)), device=DEV)
        snr = torch.as_tensor(rng.uniform(15, 30, BATCH), device=DEV)
        x = T.process(Htr[sel], xy, ph, "new", snr, gen).float()
        loss = torch.nn.functional.smooth_l1_loss(net(x) / 5.0, xy.float() / 5.0)
        opt.zero_grad(); loss.backward()
        genc = sum(float((p.grad ** 2).sum()) for n, p in net.named_parameters() if p.grad is not None and n.startswith(("c.", "e."))) ** 0.5
        opt.step(); sch.step()
        if step % 50 == 0:
            curves.append(dict(step=step, loss=float(loss.detach()), grad_encoder=genc, s=round(time.time() - t0, 1)))
        if step % every == 0 or step == steps:
            p = predict(net, Hva, VR)
            e = np.linalg.norm(p - VR["xy"], axis=1)
            curves.append(dict(step=step, val_median=float(np.median(e)), s=round(time.time() - t0, 1)))
            torch.save(dict(state=net.state_dict(), opt=opt.state_dict(), step=step), ck / f"step{step}.pt")
            if np.median(e) < best:
                best = float(np.median(e)); torch.save(dict(state=net.state_dict(), step=step), ck / "best.pt")
            print(name, curves[-1], flush=True)
        if time.time() - t0 > t_budget:
            curves.append(dict(stopped_at=step, reason="time budget")); break
    torch.save(dict(state=net.state_dict(), opt=opt.state_dict()), ck / "final.pt")
    net.load_state_dict(torch.load(ck / "best.pt", weights_only=False)["state"])
    return net, best, curves


def metrics(p, y):
    e = np.linalg.norm(p - y, axis=1)
    return dict(median=float(np.median(e)), mean=float(e.mean()), p90=float(np.quantile(e, .9)),
                within_0_5=float((e < .5).mean()), within_1=float((e < 1).mean()), within_2=float((e < 2).mean()),
                x_abs_median=float(np.median(np.abs(p[:, 0] - y[:, 0]))), y_abs_median=float(np.median(np.abs(p[:, 1] - y[:, 1]))),
                xpy_abs_median=float(np.median(np.abs((p[:, 0] + p[:, 1]) - (y[:, 0] + y[:, 1])))),
                xmy_abs_median=float(np.median(np.abs((p[:, 0] - p[:, 1]) - (y[:, 0] - y[:, 1])))),
                corr_x=float(np.corrcoef(p[:, 0], y[:, 0])[0, 1]), corr_y=float(np.corrcoef(p[:, 1], y[:, 1])[0, 1]))


def swap_labels(xy, ax, rng):
    out = xy.copy()
    for i in range(len(xy)):
        while True:
            v = rng.uniform(-5, 5)
            if abs(v - xy[i, ax]) >= 2.0:
                out[i, ax] = v; break
    return out


def evaluate(net, H, HR, name):
    y = HR["xy"]
    res = dict(n=len(y), groups=sorted(set(HR["room"].tolist())))
    p = predict(net, H, HR)
    res["model"] = metrics(p, y)
    p_off = predict(net, H, HR, kind="none")
    perm = np.random.default_rng(9).permutation(len(y))
    res["controls"] = dict(training_mean=metrics(np.zeros_like(y), y), injection_off=metrics(p_off, y), shuffled_input=metrics(p[perm], y))
    res["strongest_control_median"] = min(v["median"] for v in res["controls"].values())
    rng = np.random.default_rng(77)
    sw = {}
    for nm, axes in (("x_only", [0]), ("y_only", [1]), ("both", [0, 1])):
        y2 = y.copy()
        for ax in axes:
            y2 = swap_labels(y2, ax, rng)
        p2 = predict(net, H, HR, xy=y2)
        p2n = predict(net, H, HR, kind="none", xy=y2)
        d = p2 - p; dl = y2 - y
        r = dict(median_displacement=float(np.median(np.linalg.norm(d, axis=1))),
                 null_median_displacement=float(np.median(np.linalg.norm(p2n - p_off, axis=1))),
                 null_ties=float((np.linalg.norm(p2n - p_off, axis=1) < 1e-6).mean()))
        for ax in axes:
            r[f"correct_direction_{'xy'[ax]}"] = float((np.sign(d[:, ax]) == np.sign(dl[:, ax])).mean())
            r[f"signed_change_over_label_change_{'xy'[ax]}"] = float(np.median(d[:, ax] / dl[:, ax]))
            r[f"intended_movement_{'xy'[ax]}"] = float(np.median(np.abs(d[:, ax])))
        if len(axes) == 1:
            o = 1 - axes[0]
            r["unintended_axis_movement"] = float(np.median(np.abs(d[:, o])))
        sw[nm] = r
    res["swaps"] = sw
    snr = HR["snr"]; t = np.quantile(snr, [1 / 3, 2 / 3])
    res["by_snr"] = {k: metrics(p[m], y[m]) for k, m in (("15-20", snr < t[0]), ("20-25", (snr >= t[0]) & (snr < t[1])), ("25-30", snr >= t[1]))}
    res["by_group"] = {g: metrics(p[HR["room"] == g], y[HR["room"] == g]) for g in res["groups"]}
    res["by_quadrant"] = {q: metrics(p[m], y[m]) for q, m in (("++", (y[:, 0] >= 0) & (y[:, 1] >= 0)), ("+-", (y[:, 0] >= 0) & (y[:, 1] < 0)),
                                                              ("-+", (y[:, 0] < 0) & (y[:, 1] >= 0)), ("--", (y[:, 0] < 0) & (y[:, 1] < 0)))}
    m, s = res["model"], res["swaps"]
    res["pass_original_median_lt_1m"] = bool(m["median"] < 1.0)
    res["pass_new"] = dict(per_axis=bool(m["x_abs_median"] < 0.75 and m["y_abs_median"] < 0.75),
                           swaps_80pct=bool(s["x_only"]["correct_direction_x"] >= 0.8 and s["y_only"]["correct_direction_y"] >= 0.8),
                           unintended_lt_intended=bool(s["x_only"]["unintended_axis_movement"] < s["x_only"]["intended_movement_x"]
                                                       and s["y_only"]["unintended_axis_movement"] < s["y_only"]["intended_movement_y"]),
                           halves_strongest_control=bool(m["median"] <= 0.5 * res["strongest_control_median"]))
    res["verdict"] = "PASS" if res["pass_original_median_lt_1m"] and all(res["pass_new"].values()) else "FAIL"
    np.savez_compressed(T.OUT / f"pred_{name}.npz", pred=p, pred_injection_off=p_off, labels=y, room=HR["room"], snr=snr)
    return res


def main():
    T.OUT.mkdir(parents=True, exist_ok=True)
    out = dict(code_sha256={f: __import__("hashlib").sha256((ROOT / "simulation/v6next" / f).read_bytes()).hexdigest()[:16]
                            for f in ("learn2d.py", "learn2d_run.py")})
    with GB.Budget("learnability 2D", 60) as bud:
        bud.watchdog()
        Htr = torch.as_tensor(np.load(T.CACHE / "bg_train.npz")["h"], device=DEV)
        Hva = torch.as_tensor(np.load(T.CACHE / "bg_val.npz")["h"], device=DEV)
        Hho = torch.as_tensor(np.load(T.CACHE / "bg_holdout.npz")["h"], device=DEV)
        VR = rows_for("val", 192, 5)
        HR = rows_for("holdout", 384, 6)
        # throughput measurement (no performance read): forward/backward on random-label batches, model 1
        net = T.build("simple").to(DEV); opt = torch.optim.AdamW(net.parameters())
        gen = torch.Generator(device=DEV).manual_seed(1)
        t0 = time.time(); n = 0
        while time.time() - t0 < 15:
            sel = torch.randint(0, len(Htr), (BATCH,), device=DEV)
            x = T.process(Htr[sel], torch.zeros(BATCH, 2, device=DEV, dtype=torch.float64), torch.zeros(BATCH, 3, device=DEV, dtype=torch.float64),
                          "new", torch.full((BATCH,), 22.0, device=DEV, dtype=torch.float64), gen).float()
            l = net(x).pow(2).mean(); opt.zero_grad(); l.backward(); opt.step(); n += 1
        torch.cuda.synchronize()
        sps = n / (time.time() - t0)
        out["throughput_steps_per_s_simple"] = sps
        print("steps/s", sps, "used", round(GB.used_s() + time.time() - bud.t0), flush=True)
        for name, tb in (("simple", 190.0), ("v6enc", 190.0)):
            if bud.left() < tb + 70:
                out[name] = dict(status="PENDING (budget)"); continue
            steps = int(sps * tb * (0.8 if name == "v6enc" else 0.9))
            net, best, curves = train(name, Htr, Hva, VR, steps, bud, tb)
            res = evaluate(net, Hho, HR, name)
            out[name] = dict(steps=steps, val_best_median=best, curves=curves, holdout=res)
            (T.OUT / "results.json").write_text(json.dumps(out, indent=1))
            print(name, res["verdict"], json.dumps(res["model"]), flush=True)
    out["gpu_seconds_total"] = GB.used_s()
    (T.OUT / "results.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

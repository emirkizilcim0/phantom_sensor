"""transfer_02 phase D: per route, simulate datasets, train MH-CSI and MH-noCSI (identical steps / data / seeds,
validation-selected), evaluate the frozen test set once with controls. Positive control after the primary route.
Ledger transfer_02/gpu.jsonl; phase D cap = phase-C usage + 30 min (total <= 65 min); watchdog.
    python simulation/v6next/t2_run.py [ROUTE ...]"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation"), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
import t2_lib as TL  # noqa: E402
import gpu_budget as GB  # noqa: E402
import t2_plan as T2  # noqa: E402

GB.LEDGER = T2.OUT / "gpu.jsonl"; GB.HEART = T2.OUT / ".heartbeat.json"; GB.CAP_S = 65 * 60.0
GB.PHASE_CAP_S = min(GB.CAP_S, GB.used_s() + 30 * 60.0)
PRED = T2.OUT / "predictions"; CK = T2.CACHE / "ckpt"
BATCH = 48


def synth(sim, rows, seed, variants, cue=False, bud=None):
    out = {}
    for i in range(0, len(rows), 32):
        if bud and i % 640 == 0:
            bud.check(20)
        v = sim.simulate(rows[i:i + 32], seed * 100000 + i, variants, cue=cue)
        for k, x in v.items():
            out.setdefault(k, torch.empty((len(rows),) + tuple(x.shape[1:]), dtype=x.dtype, device="cuda"))[i:i + 32] = x
    return out


def batch_inputs(bank, rows_t, idx, x, reflect=None):
    ri = rows_t[idx, 0].long(); q = rows_t[idx, 1].long()
    geo = TL.geo_of(bank, ri).clone(); maps = bank.maps[ri].float(); tgt = bank.pos[ri, q].clone()
    if reflect is not None:                               # mirror world (CSI unchanged by symmetry): y -> -y
        f = reflect
        geo[f, :, 1] *= -1; geo[f, :, 3] *= -1; tgt[f, 1] *= -1
        maps[f] = maps[f].flip(-2)
    return x[idx].float(), geo, maps, bank.mask[ri], tgt


@torch.no_grad()
def predict(net, bank, rows, x, prefix=None):
    net.eval()
    rt = torch.as_tensor(rows, device="cuda")
    keys = ("xy", "hyp_xy", "hyp_logit", "hyp_logsig", "conf")
    out = {k: [] for k in keys}; heat = []
    for i in range(0, len(rows), 64):
        idx = torch.arange(i, min(i + 64, len(rows)), device="cuda")
        xb, geo, maps, mask, _ = batch_inputs(bank, rt, idx, x)
        if prefix is not None:
            mask = mask.clone(); mask[:, prefix:] = 0
            xb = xb * mask[:, :, None, None]; geo = geo * mask[..., None]
        o = net(xb, geo, maps, mask)
        for k in keys:
            out[k].append(o[k].float().cpu())
        heat.append(o["p"].half().cpu())
    r = {k: torch.cat(v).numpy() for k, v in out.items()}
    r["heat"] = torch.cat(heat).numpy()
    return r


def top1(r):
    k = r["hyp_logit"].argmax(1)
    return r["hyp_xy"][np.arange(len(k)), k]


def train_model(tag, use_csi, data, bank_tr, bank_va, rows_tr, rows_va, steps, bud, seed=0):
    torch.manual_seed(seed)
    net = TL.MH(use_csi=use_csi).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.15)
    rt = torch.as_tensor(rows_tr, device="cuda"); rng = np.random.default_rng(seed + 11)
    ck = CK / tag; ck.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=net.state_dict()), ck / "init.pt")
    best, curve, t0 = 1e9, [], time.time()
    vy = bank_va.pos[torch.as_tensor(rows_va[:, 0], device="cuda").long(), torch.as_tensor(rows_va[:, 1], device="cuda").long()].cpu().numpy()
    for step in range(1, steps + 1):
        net.train()
        idx = torch.as_tensor(rng.integers(0, len(rows_tr), BATCH), device="cuda")
        refl = torch.as_tensor(rng.random(BATCH) < 0.5, device="cuda")
        xb, geo, maps, mask, tgt = batch_inputs(bank_tr, rt, idx, data["x"], refl)
        o = net(xb, geo, maps, mask)
        loss, parts = TL.loss_fn(o, tgt)
        opt.zero_grad(); loss.backward()
        gcsi = sum(float((p.grad ** 2).sum()) for n, p in net.named_parameters() if p.grad is not None and ".csi." in n) ** 0.5
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step(); sch.step()
        if step % max(1, steps // 10) == 0 or step == steps:
            bud.check(15)
            r = predict(net, bank_va, rows_va, data["val_x"])
            med = float(np.median(np.linalg.norm(top1(r) - vy, axis=1)))
            curve.append(dict(step=step, loss=float(loss.detach()), **parts, grad_csi=gcsi, val_top1_median=med, s=round(time.time() - t0, 1)))
            torch.save(dict(state=net.state_dict(), step=step), ck / f"step{step}.pt")
            if med < best:
                best = med; torch.save(dict(state=net.state_dict(), step=step, val=med), ck / "best.pt")
            print(tag, curve[-1], flush=True)
    torch.save(dict(state=net.state_dict(), opt=opt.state_dict()), ck / "final.pt")
    net.load_state_dict(torch.load(ck / "best.pt", weights_only=False)["state"])
    return net, best, curve


def main():
    routes = sys.argv[1:] or ["DIV5", "COL5", "COL3"]
    PRED.mkdir(parents=True, exist_ok=True)
    log = {}
    with GB.Budget("transfer_02 phase D " + ",".join(routes), 60) as bud:
        bud.watchdog()
        print("phase cap", GB.PHASE_CAP_S, "used", round(GB.used_s()), flush=True)
        for route in routes:
            if bud.left() < 300:
                log[route] = "SKIPPED (budget)"; continue
            t0 = time.time()
            btr, rtr_rooms = TL.bank_for("train", route); bva, rva_rooms = TL.bank_for("val", route); bte, rte_rooms = TL.bank_for("test", route)
            rows_tr = TL.schedule(btr, rtr_rooms, 8, 101); rows_va = TL.schedule(bva, rva_rooms, 4, 202); rows_te = TL.schedule(bte, rte_rooms, 8, 303)
            str_, sva, ste = TL.Sim(btr), TL.Sim(bva), TL.Sim(bte)
            data = synth(str_, rows_tr, 11, ["x"], bud=bud)
            data["val_x"] = synth(sva, rows_va, 22, ["x"])["x"]
            test = synth(ste, rows_te, 33, ["x", "swap", "off", "clean"], bud=bud)
            t_syn = time.time() - t0
            # steps from measured throughput (no performance read), equal for both models of this route
            net = TL.MH(True).cuda(); opt = torch.optim.AdamW(net.parameters()); rt = torch.as_tensor(rows_tr, device="cuda")
            ts = time.time(); n = 0
            while time.time() - ts < 10:
                idx = torch.randint(0, len(rows_tr), (BATCH,), device="cuda")
                xb, geo, maps, mask, tgt = batch_inputs(btr, rt, idx, data["x"])
                l, _ = TL.loss_fn(net(xb, geo, maps, mask), tgt); opt.zero_grad(); l.backward(); opt.step(); n += 1
            torch.cuda.synchronize(); sps = n / (time.time() - ts); del net, opt
            per_model = min(240.0, (bud.left() - 120) / (2 + (1 if route == routes[0] else 0)) / 1.25)
            steps = int(sps * per_model)
            res = dict(route=route, steps=steps, steps_per_s=sps, synth_s=round(t_syn, 1), n_train=len(rows_tr), n_val=len(rows_va), n_test=len(rows_te))
            for tag, use_csi in (("csi", True), ("nocsi", False)):
                net, best, curve = train_model(f"{route}_{tag}", use_csi, data, btr, bva, rows_tr, rows_va, steps, bud)
                res[tag] = dict(val_best=best, curve=curve)
                pr = {f"{tag}/{k}": v for k, v in predict(net, bte, rows_te, test["x"]).items()}
                if use_csi:
                    for var in ("swap", "off", "clean"):
                        r = predict(net, bte, rows_te, test[var]); pr.update({f"csi_{var}/{k}": v for k, v in r.items() if k != "heat"})
                    # within-room shuffled CSI: permute inputs among trials of the same room
                    perm = np.arange(len(rows_te)); rng = np.random.default_rng(5)
                    for i in np.unique(rows_te[:, 0]):
                        m = np.flatnonzero(rows_te[:, 0] == i); perm[m] = rng.permutation(m)
                    r = predict(net, bte, rows_te, test["x"][torch.as_tensor(perm, device="cuda")]); pr.update({f"csi_shuffled/{k}": v for k, v in r.items() if k != "heat"})
                for p in range(1, int(bte.mask.sum(1).max()) + 1):
                    r = predict(net, bte, rows_te, test["x"], prefix=p); pr[f"{tag}_prefix{p}/top1"] = top1(r)
                np.savez_compressed(PRED / f"{route}_{tag}.npz", rows=rows_te, target=bte.pos[torch.as_tensor(rows_te[:, 0], device="cuda").long(),
                                    torch.as_tensor(rows_te[:, 1], device="cuda").long()].cpu().numpy(),
                                    donor=bte.pos[torch.as_tensor(rows_te[:, 0], device="cuda").long(), torch.as_tensor(rows_te[:, 2], device="cuda").long()].cpu().numpy(),
                                    rooms=np.array([r["room"] for r in rte_rooms]), **pr)
                del net
            if route == routes[0] and bud.left() > 200:         # positive control (strong planted 2-D cue), CSI model, this route
                pc = synth(str_, rows_tr[: len(rows_tr) // 2], 44, ["x"], cue=True, bud=bud)
                pc["val_x"] = synth(sva, rows_va, 55, ["x"], cue=True)["x"]
                net, best, curve = train_model(f"{route}_planted", True, pc, btr, bva, rows_tr[: len(rows_tr) // 2], rows_va, max(200, steps // 2), bud)
                res["planted"] = dict(val_best=best, curve=curve, rule="validation Top-1 median < 1.0 m")
                del net, pc
            log[route] = res
            (T2.OUT / "run_log.json").write_text(json.dumps(log, indent=1, default=float))
            del data, test; torch.cuda.empty_cache()
    log["gpu_used_s"] = GB.used_s()
    (T2.OUT / "run_log.json").write_text(json.dumps(log, indent=1, default=float))


if __name__ == "__main__":
    main()

"""GPU-B-lite training and evaluation (GPU; ledger GPU_B_LEDGER.jsonl, hard watchdog). Frozen design:
04_dataset_design/gpub_frozen.json and GPU_B_LITE_AMENDMENT.md.

Runs (identical steps, batch, optimizer, seeds; validation-selected checkpoints):
  planted   positive control: target coordinates written into the CSI (must be learned)
  full      V6Loc (CSI + map + geometry), modality dropout
  maponly   V6Loc without CSI (deployable non-CSI baseline)
  noperson  V6Loc trained and evaluated without a person in the radio channel (body gain 0)
  shuffled  CSI synthesized for another position of the same room, label of the target
  randlabel per-room fixed random permutation of position labels during training
  csionly   (optional, budget permitting) V6Loc without maps
Evaluation on the unseen test buildings with identical samples for every model.

    python simulation/v6next/gpub_train.py measure        (50-step timing)
    python simulation/v6next/gpub_train.py run --steps N  (all runs in priority order + evaluation)
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
import torch  # noqa: E402

import gpu_budget as GB  # noqa: E402
GB.LEDGER = ROOT / "slam_out/v6_next/GPU_B_LEDGER.jsonl"
GB.HEART = ROOT / "slam_out/v6_next/.gpu_b_heartbeat.json"
GB.CAP_S = 110 * 60.0
import gpub_lib as L  # noqa: E402
GB.PHASE_CAP_S = None
import model_v6 as M  # noqa: E402

OUT = ROOT / "slam_out/v6_next/gpub"
CK = Path("D:/kiroshi_cache/v6_next/gpub_ckpt")
DEV = "cuda"
BATCH = 24
PRIOR_P = dict(B=0.3, BS=0.3, L=0.3, S=0.1)
TRAIN_SECTORS = [(45, 180), (225, 360)]
UNSEEN_SECTORS = [(0, 45), (180, 225)]


def sample_yaw(rng, n, sectors):
    w = np.array([b - a for a, b in sectors], float); w /= w.sum()
    k = rng.choice(len(sectors), n, p=w)
    return np.radians(np.array([rng.uniform(*sectors[i]) for i in k]))


def load_bank(parts):
    names = [r for p in parts for r in (L.FZ["split"][p][:10] if p == "train" else L.FZ["split"][p])]   # addendum R2
    rooms = [(r, L.build_bank(r)) for r in names]
    return [b for _, b in rooms if b is not None], [r for r, b in rooms if b is None]


class Sampler:
    def __init__(self, bank, seed):
        self.b, self.rng = bank, np.random.default_rng(seed)
        self.perm = [np.random.default_rng([i, 77]).permutation(int(q)) for i, q in enumerate(bank.Q.tolist())]

    def train(self, n, kind):
        rng, b = self.rng, self.b
        ri = rng.integers(0, len(b.rooms), n)
        q = np.array([rng.integers(0, int(b.Q[i])) for i in ri])
        qc = q.copy()
        if kind == "shuffled":
            qc = np.array([(qq + rng.integers(1, int(b.Q[i]))) % int(b.Q[i]) for qq, i in zip(q, ri)])
        mk = list(rng.choice(list(PRIOR_P), n, p=list(PRIOR_P.values())))
        return dict(ri=ri, q=q, qc=qc, yaw=sample_yaw(rng, n, TRAIN_SECTORS), mk=mk, snr=rng.uniform(15, 30, n),
                    label_q=np.array([self.perm[i][qq] for i, qq in zip(ri, q)]) if kind == "randlabel" else q)


def fixed_eval_set(bank, motions, reps, seed, unseen_every=2):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(len(bank.rooms)):
        for q in range(int(bank.Q[i])):
            for mk in motions:
                for r in range(reps):
                    unseen = (r % unseen_every == 1)
                    yaw = sample_yaw(rng, 1, UNSEEN_SECTORS if unseen else TRAIN_SECTORS)[0]
                    rows.append(dict(ri=i, q=q, mk=mk, r=r, yaw=float(yaw), unseen_yaw=unseen, snr=float(rng.uniform(15, 30)),
                                     seed=int(rng.integers(2**31))))
    return rows


def run_batch(syn, net, rows, kind, gain=1.0, snr=None, qc=None, planted=False):
    dev = DEV
    ri = torch.tensor([r["ri"] for r in rows], device=dev); q = torch.tensor([r["q"] for r in rows], device=dev)
    qcs = q if qc is None else torch.tensor(qc, device=dev)
    g = torch.Generator(device=dev).manual_seed(rows[0]["seed"])
    snr_t = torch.tensor([r["snr"] if snr is None else snr for r in rows], device=dev, dtype=torch.float64)
    x, geo, maps, mask, tgt = syn.batch(ri, q, qcs, torch.tensor([r["yaw"] for r in rows], device=dev), [r["mk"] for r in rows],
                                        torch.full((len(rows),), gain, device=dev, dtype=torch.float64), snr_t, g, planted=planted)
    with torch.no_grad():
        o = net(x, geo, maps, mask)
    return o, tgt


def evaluate(syn, net, rows, kind, gain=1.0, snr=None, qc_list=None, planted=False, bs=32):
    net.eval()
    xy, conf, p_zone, ent = [], [], [], []
    tg = []
    for k in range(0, len(rows), bs):
        chunk = rows[k:k + bs]
        qc = None if qc_list is None else qc_list[k:k + bs]
        o, t = run_batch(syn, net, chunk, kind, gain, snr, qc, planted)
        xy.append(o["xy"].cpu()); conf.append(o["conf"].cpu()); tg.append(t.cpu())
        p = o["p"].reshape(-1, 48, 48)
        z = p.reshape(-1, 6, 8, 6, 8).sum((2, 4)).reshape(-1, 36)                 # 2.4 m zones
        p_zone.append(z.argmax(-1).cpu())
        ent.append((-(o["p"] * torch.log(o["p"] + 1e-12)).sum(-1)).cpu())
    return dict(xy=torch.cat(xy).numpy(), conf=torch.cat(conf).numpy(), zone=torch.cat(p_zone).numpy(),
                entropy=torch.cat(ent).numpy(), target=torch.cat(tg).numpy())


def zone_of(xy):
    i = np.clip(np.floor((xy[:, 1] + 7.2) / 2.4), 0, 5).astype(int); j = np.clip(np.floor((xy[:, 0] + 7.2) / 2.4), 0, 5).astype(int)
    return i * 6 + j


def train_run(kind, bank_tr, bank_va, steps, bud, seed=0):
    torch.manual_seed(seed)
    syn_tr, syn_va = L.Synth(bank_tr, DEV), L.Synth(bank_va, DEV)
    net = M.V6Loc(use_csi=kind != "maponly", use_map=kind != "csionly", grid_in=96, cell_in=0.15, grid_out=48).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.15)
    smp = Sampler(bank_tr, seed)
    val_rows = fixed_eval_set(bank_va, ["B", "L"], 1, 5150, unseen_every=99)[::2]        # 6 rooms x 16 positions x 2 motions
    gain = 0.0 if kind == "noperson" else 1.0
    planted = kind == "planted"
    ck = CK / kind
    ck.mkdir(parents=True, exist_ok=True)
    curves, best, t0 = [], 1e9, time.time()
    save_at = {0, steps // 10, steps // 4, steps // 2, 3 * steps // 4, steps}
    gen = torch.Generator(device=DEV).manual_seed(seed * 7919 + 1)
    for step in range(steps + 1):
        if step in save_at:
            torch.save(dict(state=net.state_dict(), step=step, kind=kind), ck / f"step{step}.pt")
        if step % max(1, steps // 6) == 0 or step == steps:
            bud.check(60)
            e = evaluate(syn_va, net, val_rows, kind, gain=gain, planted=planted)
            err = np.linalg.norm(e["xy"] - e["target"], axis=1)
            rec = dict(step=step, val_median=float(np.median(err)), val_within1=float((err < 1).mean()), entropy=float(np.median(e["entropy"])),
                       pred_spread=float(e["xy"].std(0).mean()), s=round(time.time() - t0, 1))
            if kind not in ("maponly",):
                net_csi_off = evaluate_dropcsi(syn_va, net, val_rows[:96], gain, planted)
                rec["val_median_csi_removed"] = net_csi_off
            curves.append(rec)
            if rec["val_median"] < best:
                best = rec["val_median"]
                torch.save(dict(state=net.state_dict(), step=step, kind=kind, val_median=best), ck / "best.pt")
            print(kind, json.dumps(rec), flush=True)
        if step == steps:
            break
        net.train()
        s = smp.train(BATCH, kind)
        ri = torch.tensor(s["ri"], device=DEV)
        x, geo, maps, mask, _ = syn_tr.batch(ri, torch.tensor(s["q"], device=DEV), torch.tensor(s["qc"], device=DEV),
                                             torch.tensor(s["yaw"], device=DEV), s["mk"], torch.full((BATCH,), gain, device=DEV, dtype=torch.float64),
                                             torch.tensor(s["snr"], device=DEV, dtype=torch.float64), gen, planted=planted)
        tgt = bank_tr.pos[ri, torch.tensor(s["label_q"], device=DEV)]
        r = torch.rand(BATCH, device=DEV)
        dc = (r < 0.15) if kind in ("full", "planted", "shuffled", "randlabel", "noperson") else None
        dm = ((r >= 0.15) & (r < 0.40)) if kind in ("full", "planted", "shuffled", "randlabel", "noperson") else None
        o = net(x, geo, maps, mask, drop_csi=dc, drop_map=dm)
        loss = M.loss_fn(o, tgt)[0]
        opt.zero_grad(); loss.backward()
        gcsi = sum(float((p.grad ** 2).sum()) for n, p in net.named_parameters() if p.grad is not None and n.startswith("csi.")) ** 0.5
        opt.step(); sched.step()
        if step % 50 == 0:
            curves.append(dict(step=step, train_loss=float(loss.detach()), grad_csi=gcsi))
    (OUT / f"curves_{kind}.json").write_text(json.dumps(curves))
    net.load_state_dict(torch.load(ck / "best.pt", weights_only=False)["state"])
    return net, best


def evaluate_dropcsi(syn, net, rows, gain, planted):
    net.eval()
    errs = []
    for k in range(0, len(rows), 32):
        chunk = rows[k:k + 32]
        ri = torch.tensor([r["ri"] for r in chunk], device=DEV); q = torch.tensor([r["q"] for r in chunk], device=DEV)
        g = torch.Generator(device=DEV).manual_seed(chunk[0]["seed"])
        x, geo, maps, mask, tgt = syn.batch(ri, q, q, torch.tensor([r["yaw"] for r in chunk], device=DEV), [r["mk"] for r in chunk],
                                            torch.full((len(chunk),), gain, device=DEV, dtype=torch.float64),
                                            torch.tensor([r["snr"] for r in chunk], device=DEV, dtype=torch.float64), g, planted=planted)
        with torch.no_grad():
            o = net(x, geo, maps, mask, drop_csi=torch.ones(len(chunk), dtype=torch.bool, device=DEV))
        errs.append((o["xy"] - tgt).norm(dim=-1).cpu().numpy())
    return float(np.median(np.concatenate(errs)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["measure", "run"])
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--runs", default="planted,full,maponly,noperson,shuffled,randlabel")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tr, miss_tr = load_bank(["train"]); va, miss_va = load_bank(["val"]); te, miss_te = load_bank(["test"])
    info = dict(train_rooms=[r["room"] for r in tr], val_rooms=[r["room"] for r in va], test_rooms=[r["room"] for r in te],
                missing=dict(train=miss_tr, val=miss_va, test=miss_te))
    print(json.dumps(info), flush=True)
    btr, bva, bte = L.Bank(tr, DEV), L.Bank(va, DEV), L.Bank(te, DEV)
    with GB.Budget(f"GPU-B-lite {a.mode}", 60) as bud:
        bud.watchdog()
        if a.mode == "measure":
            t0 = time.time()
            train_run("full", btr, bva, a.steps, bud)
            print("seconds for", a.steps, "steps incl. validation:", round(time.time() - t0, 1), flush=True)
            return
        results = dict(info=info, steps=a.steps, batch=BATCH)
        test_rows = fixed_eval_set(bte, ["B", "BS", "L", "S"], 2, 9090)
        syn_te = L.Synth(bte, DEV)
        rng = np.random.default_rng(31)
        donors = []
        for r in test_rows:
            P = bte.pos[r["ri"], :int(bte.Q[r["ri"]])].cpu().numpy()
            far = np.flatnonzero(np.linalg.norm(P - P[r["q"]], axis=1) >= 1.0)
            donors.append(int(rng.choice(far)) if len(far) else r["q"])
        (OUT / "test_rows.json").write_text(json.dumps(dict(rows=test_rows, donors=donors, rooms=info["test_rooms"],
                                                             meta=[m for m in bte.meta])))
        for kind in a.runs.split(","):
            est_run = a.steps * 0.30 + (240 if kind == "full" else 90)
            if bud.left() < est_run + 30:
                results.setdefault("skipped", []).append(kind)
                (OUT / "runs_done.json").write_text(json.dumps(results, indent=1))
                print("SKIP (budget)", kind, flush=True)
                continue
            net, best = train_run(kind, btr, bva, a.steps, bud)
            res = dict(val_best_median=best)
            gain = 0.0 if kind == "noperson" else 1.0
            res["test"] = evaluate(syn_te, net, test_rows, kind, gain=gain, planted=kind == "planted")
            if kind == "full":
                syn_trb = L.Synth(btr, DEV)
                fam_rows = fixed_eval_set(btr, ["B", "L"], 1, 4242, unseen_every=99)[::3]
                res["train_familiar"] = evaluate(syn_trb, net, fam_rows, kind)
                (OUT / "familiar_rows.json").write_text(json.dumps(fam_rows))
                res["test_noperson_input"] = evaluate(syn_te, net, test_rows, kind, gain=0.0)
                res["swap"] = evaluate(syn_te, net, test_rows, kind, qc_list=donors)
                for snr in (15.0, 25.0, 35.0):
                    res[f"test_snr{int(snr)}"] = evaluate(syn_te, net, test_rows, kind, snr=snr)
            np.savez_compressed(OUT / f"pred_{kind}.npz", **{f"{k}/{kk}": vv for k, v in res.items() if isinstance(v, dict) for kk, vv in v.items()},
                                val_best=best)
            results[kind] = dict(val_best_median=best)
            (OUT / "runs_done.json").write_text(json.dumps(results, indent=1))
        (OUT / "test_rows.json").write_text(json.dumps(dict(rows=test_rows, donors=donors, rooms=info["test_rooms"],
                                                             meta=[m for m in bte.meta])))


if __name__ == "__main__":
    main()

"""transfer_02 deviation D2: natural-CSI CSI-first training on DIV5 ("DIV5cf"), scored against the existing DIV5 MH-noCSI.
Same schedules/seeds as t2_run. Cap: ledger used + 600 s (user-approved).
    python simulation/v6next/t2_cf.py [--smoke]"""
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation"), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
import t2_lib as TL  # noqa: E402
import gpu_budget as GB  # noqa: E402
import t2_plan as T2  # noqa: E402
from t2_run import synth, batch_inputs, predict, top1, BATCH, PRED  # noqa: E402
from t2_pc import Pre, val_pre  # noqa: E402

SMOKE = "--smoke" in sys.argv
GB.LEDGER = T2.OUT / "gpu.jsonl"; GB.HEART = T2.OUT / ".heartbeat.json"
GB.CAP_S = 3542.0 + 600.0                                  # D2, smoke included
GB.PHASE_CAP_S = None
CK = T2.CACHE / "ckpt" / "DIV5cf"
S1, S2 = (10, 10) if SMOKE else (2700, 2847)


def main():
    res = {}
    with GB.Budget("transfer_02 D2 natural CSI-first DIV5", 60) as bud:
        bud.watchdog()
        btr, rtr = TL.bank_for("train", "DIV5"); bva, rva = TL.bank_for("val", "DIV5"); bte, rte = TL.bank_for("test", "DIV5")
        rows_tr = TL.schedule(btr, rtr, 8, 101); rows_va = TL.schedule(bva, rva, 4, 202); rows_te = TL.schedule(bte, rte, 8, 303)
        if SMOKE:
            rows_tr, rows_va, rows_te = rows_tr[:64], rows_va[:32], rows_te[:32]
        data = synth(TL.Sim(btr), rows_tr, 11, ["x"], bud=bud)
        data["val_x"] = synth(TL.Sim(bva), rows_va, 22, ["x"])["x"]
        test = synth(TL.Sim(bte), rows_te, 33, ["x", "swap", "off", "clean"], bud=bud)
        torch.manual_seed(0)
        mh = TL.MH(True).cuda(); pre = Pre(mh).cuda()
        rt = torch.as_tensor(rows_tr, device="cuda"); rng = np.random.default_rng(7)
        CK.mkdir(parents=True, exist_ok=True)
        opt = torch.optim.AdamW(pre.parameters(), lr=2e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=S1, pct_start=0.15)
        c1, t0 = [], time.time()
        for step in range(1, S1 + 1):
            pre.train()
            idx = torch.as_tensor(rng.integers(0, len(rows_tr), 64), device="cuda")
            refl = torch.as_tensor(rng.random(64) < 0.5, device="cuda")
            xb, geo, _, mask, tgt = batch_inputs(btr, rt, idx, data["x"], refl)
            loss = F.smooth_l1_loss(pre(xb, geo, mask), tgt)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(pre.parameters(), 5.0); opt.step(); sch.step()
            if step % max(1, S1 // 6) == 0 or step == S1:
                bud.check(10)
                c1.append(dict(step=step, loss=float(loss), val_median=val_pre(pre, bva, rows_va, data["val_x"]), s=round(time.time() - t0, 1)))
                print("stage1", c1[-1], flush=True)
        res["stage1"] = dict(steps=S1, curve=c1)
        csi_p = [p for n, p in mh.named_parameters() if n.startswith("loc.csi.") or n.startswith("loc.geo.")]
        ids = {id(p) for p in csi_p}; rest = [p for p in mh.parameters() if id(p) not in ids]
        opt = torch.optim.AdamW([dict(params=rest, lr=1e-3), dict(params=csi_p, lr=3e-4)], weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[1e-3, 3e-4], total_steps=S2, pct_start=0.15)
        vy = bva.pos[torch.as_tensor(rows_va[:, 0], device="cuda").long(), torch.as_tensor(rows_va[:, 1], device="cuda").long()].cpu().numpy()
        c2, best, t0 = [], 1e9, time.time()
        for step in range(1, S2 + 1):
            mh.train()
            idx = torch.as_tensor(rng.integers(0, len(rows_tr), BATCH), device="cuda")
            refl = torch.as_tensor(rng.random(BATCH) < 0.5, device="cuda")
            xb, geo, maps, mask, tgt = batch_inputs(btr, rt, idx, data["x"], refl)
            loss, parts = TL.loss_fn(mh(xb, geo, maps, mask), tgt)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(mh.parameters(), 5.0); opt.step(); sch.step()
            if step % max(1, S2 // 10) == 0 or step == S2:
                bud.check(25)
                r = predict(mh, bva, rows_va, data["val_x"])
                med = float(np.median(np.linalg.norm(top1(r) - vy, axis=1)))
                c2.append(dict(step=step, loss=float(loss), **parts, val_top1_median=med, s=round(time.time() - t0, 1)))
                print("stage2", c2[-1], flush=True)
                if med < best:
                    best = med; torch.save(mh.state_dict(), CK / "best.pt")
        mh.load_state_dict(torch.load(CK / "best.pt"))
        res["stage2"] = dict(steps=S2, curve=c2, val_best=best)
        bud.check(20)
        pr = {f"csi/{k}": v for k, v in predict(mh, bte, rows_te, test["x"]).items()}
        for var in ("swap", "off", "clean"):
            pr.update({f"csi_{var}/{k}": v for k, v in predict(mh, bte, rows_te, test[var]).items() if k != "heat"})
        perm = np.arange(len(rows_te)); prng = np.random.default_rng(5)
        for i in np.unique(rows_te[:, 0]):
            m = np.flatnonzero(rows_te[:, 0] == i); perm[m] = prng.permutation(m)
        pr.update({f"csi_shuffled/{k}": v for k, v in predict(mh, bte, rows_te, test["x"][torch.as_tensor(perm, device="cuda")]).items() if k != "heat"})
        for p in range(1, 6):
            pr[f"csi_prefix{p}/top1"] = top1(predict(mh, bte, rows_te, test["x"], prefix=p))
        ri = torch.as_tensor(rows_te[:, 0], device="cuda").long()
        if not SMOKE:
            old = dict(np.load(PRED / "DIV5_csi.npz"))
            assert np.array_equal(old["rows"], rows_te), "test schedule differs from the main DIV5 run"
            np.savez_compressed(PRED / "DIV5cf_csi.npz", rows=rows_te, target=bte.pos[ri, torch.as_tensor(rows_te[:, 1], device="cuda").long()].cpu().numpy(),
                                donor=bte.pos[ri, torch.as_tensor(rows_te[:, 2], device="cuda").long()].cpu().numpy(), rooms=np.array([r["room"] for r in rte]), **pr)
            shutil.copy(PRED / "DIV5_nocsi.npz", PRED / "DIV5cf_nocsi.npz")
    res["gpu_used_total_s"] = GB.used_s()
    if not SMOKE:
        (T2.OUT / "csi_first_natural.json").write_text(json.dumps(res, indent=1))
    print("DONE val_best", round(best, 3), "gpu", round(res["gpu_used_total_s"]))


if __name__ == "__main__":
    main()

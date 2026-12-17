"""transfer_02 follow-up: CSI-first positive control (DIV5, strong planted 2-D cue, ESP32 chain).
Stage 1: geometry + CSI encoder of MH pretrained alone (masked mean over stops -> 2-D regression).
Stage 2: full MH (heatmap + K=3) initialised from stage 1; CSI branch at 0.3x learning rate.
Rule (frozen before running, same as transfer_02): validation Top-1 median < 1.0 m.
Ledger transfer_02/gpu.jsonl; this run capped at 600 s (total stays <= 65 min).
    python simulation/v6next/t2_pc.py"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation"), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
import t2_lib as TL  # noqa: E402
import gpu_budget as GB  # noqa: E402
import t2_plan as T2  # noqa: E402
from t2_run import synth, batch_inputs, predict, top1, BATCH  # noqa: E402

GB.LEDGER = T2.OUT / "gpu.jsonl"; GB.HEART = T2.OUT / ".heartbeat.json"; GB.CAP_S = 65 * 60.0
GB.PHASE_CAP_S = min(GB.CAP_S, GB.used_s() + 600.0)
CK = T2.CACHE / "ckpt" / "DIV5_csifirst"
SMOKE = "--smoke" in sys.argv
DEV = "cuda"  # smoke also on GPU (charged to the ledger)


class Pre(nn.Module):
    """Stage-1 model: MH.loc.geo + MH.loc.csi + small head; no map."""

    def __init__(self, mh):
        super().__init__()
        self.geo, self.csi = mh.loc.geo, mh.loc.csi
        self.h = nn.Sequential(nn.Linear(self.csi.out[-1].out_features, 64), nn.GELU(), nn.Linear(64, 2))

    def forward(self, x, geo, mask):
        B, S = x.shape[:2]
        g = self.geo(geo.reshape(B * S, -1))
        e = self.csi(x.reshape(B * S, x.shape[2], 52), g).reshape(B, S, -1)
        e = (e * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        return self.h(e) * 5.0


def val_pre(pre, bank, rows, x):
    pre.eval(); rt = torch.as_tensor(rows, device=DEV); out = []
    with torch.no_grad():
        for i in range(0, len(rows), 64):
            idx = torch.arange(i, min(i + 64, len(rows)), device=DEV)
            xb, geo, _, mask, tgt = batch_inputs(bank, rt, idx, x)
            out.append((pre(xb, geo, mask) - tgt).norm(dim=1).cpu())
    return float(torch.cat(out).median())


def main():
    res = dict(rule="validation Top-1 median < 1.0 m", previous_fused_planted_val=2.178)
    with GB.Budget("transfer_02 CSI-first positive control", 60) as bud:
        bud.watchdog()
        btr, rtr = TL.bank_for("train", "DIV5"); bva, rva = TL.bank_for("val", "DIV5")
        rows_tr = TL.schedule(btr, rtr, 8, 101); rows_va = TL.schedule(bva, rva, 4, 202)
        if SMOKE:
            rows_tr, rows_va = rows_tr[:64], rows_va[:32]
        data = synth(TL.Sim(btr), rows_tr, 44, ["x"], cue=True, bud=bud)
        data["val_x"] = synth(TL.Sim(bva), rows_va, 55, ["x"], cue=True)["x"]
        torch.manual_seed(0)
        mh = TL.MH(True).to(DEV); pre = Pre(mh).to(DEV)
        rt = torch.as_tensor(rows_tr, device=DEV); rng = np.random.default_rng(7)
        CK.mkdir(parents=True, exist_ok=True)
        # ---- stage 1: steps fixed from remaining budget (no performance read)
        s1 = 20 if SMOKE else int(min(4000, 13.0 * 0.42 * (bud.left() - 60)))
        opt = torch.optim.AdamW(pre.parameters(), lr=2e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=s1, pct_start=0.15)
        t0, c1 = time.time(), []
        for step in range(1, s1 + 1):
            pre.train()
            idx = torch.as_tensor(rng.integers(0, len(rows_tr), 64), device=DEV)
            xb, geo, _, mask, tgt = batch_inputs(btr, rt, idx, data["x"])        # no reflection: planted cue is not mirror-symmetric
            loss = F.smooth_l1_loss(pre(xb, geo, mask), tgt)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(pre.parameters(), 5.0); opt.step(); sch.step()
            if step % max(1, s1 // 8) == 0 or step == s1:
                bud.check(10)
                c1.append(dict(step=step, loss=float(loss), val_median=val_pre(pre, bva, rows_va, data["val_x"]), s=round(time.time() - t0, 1)))
                print("stage1", c1[-1], flush=True)
        res["stage1"] = dict(steps=s1, curve=c1, val_median=c1[-1]["val_median"])
        torch.save(pre.state_dict(), CK / "stage1.pt")
        # ---- stage 2: fused MH from stage-1 encoder
        s2 = 20 if SMOKE else int(min(3000, 11.0 * (bud.left() - 45) / 1.15))
        csi_p = [p for n, p in mh.named_parameters() if n.startswith("loc.csi.") or n.startswith("loc.geo.")]
        ids = {id(p) for p in csi_p}; rest = [p for p in mh.parameters() if id(p) not in ids]
        opt = torch.optim.AdamW([dict(params=rest, lr=1e-3), dict(params=csi_p, lr=3e-4)], weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[1e-3, 3e-4], total_steps=s2, pct_start=0.15)
        vy = bva.pos[torch.as_tensor(rows_va[:, 0], device=DEV).long(), torch.as_tensor(rows_va[:, 1], device=DEV).long()].cpu().numpy()
        t0, c2, best = time.time(), [], 1e9
        for step in range(1, s2 + 1):
            mh.train()
            idx = torch.as_tensor(rng.integers(0, len(rows_tr), BATCH), device=DEV)
            xb, geo, maps, mask, tgt = batch_inputs(btr, rt, idx, data["x"])
            loss, parts = TL.loss_fn(mh(xb, geo, maps, mask), tgt)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(mh.parameters(), 5.0); opt.step(); sch.step()
            if step % max(1, s2 // 8) == 0 or step == s2:
                bud.check(10)
                r = predict(mh, bva, rows_va, data["val_x"])
                med = float(np.median(np.linalg.norm(top1(r) - vy, axis=1)))
                c2.append(dict(step=step, loss=float(loss), **parts, val_top1_median=med, s=round(time.time() - t0, 1)))
                print("stage2", c2[-1], flush=True)
                if med < best:
                    best = med; torch.save(mh.state_dict(), CK / "best.pt")
        mh.load_state_dict(torch.load(CK / "best.pt"))
        r0 = predict(mh, bva, rows_va, torch.zeros_like(data["val_x"]))            # CSI removed at inference
        res["stage2"] = dict(steps=s2, curve=c2, val_top1_median=best,
                             val_top1_median_csi_zeroed=float(np.median(np.linalg.norm(top1(r0) - vy, axis=1))))
        res["passed"] = best < 1.0
    res["gpu_used_total_s"] = GB.used_s()
    if not SMOKE:
        (T2.OUT / "csi_first_control.json").write_text(json.dumps(res, indent=1))
    print("RESULT stage1", round(res["stage1"]["val_median"], 3), "stage2", round(best, 3), "csi-zeroed", round(res["stage2"]["val_top1_median_csi_zeroed"], 3), "passed", res["passed"])


if __name__ == "__main__":
    main()

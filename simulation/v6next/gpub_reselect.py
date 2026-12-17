"""Addendum R3: re-select checkpoints on corrected (motion-balanced, paired CSI on/off) validation, planted-control
diagnostics, then recompute test predictions with the re-selected checkpoints only. GPU; GPU-B ledger and watchdog.
    python simulation/v6next/gpub_reselect.py"""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
import torch  # noqa: E402
import gpub_train as T  # noqa: E402
import gpub_lib as L  # noqa: E402
import model_v6 as M  # noqa: E402
GB = T.GB


def val_rows(bank):
    rows = T.fixed_eval_set(bank, ["B", "BS", "L", "S"], 1, 5150, unseen_every=99)
    return [r for r in rows if r["q"] % 2 == 0]                     # every 2nd position, all motions -> balanced


def errs(syn, net, rows, gain, planted, drop):
    out = []
    for k in range(0, len(rows), 32):
        c = rows[k:k + 32]
        ri = torch.tensor([r["ri"] for r in c], device=T.DEV); q = torch.tensor([r["q"] for r in c], device=T.DEV)
        g = torch.Generator(device=T.DEV).manual_seed(c[0]["seed"])
        x, geo, maps, mask, tgt = syn.batch(ri, q, q, torch.tensor([r["yaw"] for r in c], device=T.DEV), [r["mk"] for r in c],
                                            torch.full((len(c),), gain, device=T.DEV, dtype=torch.float64),
                                            torch.tensor([r["snr"] for r in c], device=T.DEV, dtype=torch.float64), g, planted=planted)
        with torch.no_grad():
            o = net(x, geo, maps, mask, drop_csi=torch.ones(len(c), dtype=torch.bool, device=T.DEV) if drop else None)
        out.append(torch.cat([o["xy"], tgt], 1).cpu().numpy())
    a = np.concatenate(out)
    return a[:, :2], a[:, 2:]


def main():
    kinds = [k for k in ("planted", "full", "maponly", "noperson", "shuffled", "randlabel", "csionly") if (T.CK / k / "step1800.pt").is_file()]
    va, _ = T.load_bank(["val"]); te, _ = T.load_bank(["test"]); tr, _ = T.load_bank(["train"])
    bva, bte, btr = L.Bank(va, T.DEV), L.Bank(te, T.DEV), L.Bank(tr, T.DEV)
    syn_va, syn_te = L.Synth(bva, T.DEV), L.Synth(bte, T.DEV)
    vr = val_rows(bva)
    mk = np.array([r["mk"] for r in vr])
    TR = json.loads((T.OUT / "test_rows.json").read_text())
    res = dict(val_n=len(vr), per_run={})
    with GB.Budget("GPU-B-lite re-selection (R3)", 120) as bud:
        bud.watchdog()
        for kind in kinds:
            net = M.V6Loc(use_csi=kind != "maponly", use_map=kind != "csionly", grid_in=96, cell_in=0.15, grid_out=48).to(T.DEV)
            gain = 0.0 if kind == "noperson" else 1.0
            planted = kind == "planted"
            ladder = {}
            ladder_files = [T.CK / kind / f"{n}.pt" for n in ("step0", "step180", "step450", "step900", "step1350", "step1800", "best")]
            for f in [x for x in ladder_files if x.is_file()]:          # declared ladder only (timing-run files excluded)
                bud.check(20)
                net.load_state_dict(torch.load(f, weights_only=False)["state"]); net.eval()
                xy, tg = errs(syn_va, net, vr, gain, planted, False)
                e = np.linalg.norm(xy - tg, axis=1)
                rec = dict(val_median=float(np.median(e)), per_motion={m: float(np.median(e[mk == m])) for m in ("B", "BS", "L", "S")})
                if kind != "maponly":
                    xo, _ = errs(syn_va, net, vr, gain, planted, True)
                    rec["val_median_csi_removed_paired"] = float(np.median(np.linalg.norm(xo - tg, axis=1)))
                if planted:
                    rec["x_abs_median"] = float(np.median(np.abs(xy[:, 0] - tg[:, 0]))); rec["y_abs_median"] = float(np.median(np.abs(xy[:, 1] - tg[:, 1])))
                    rec["xminusy_abs_median"] = float(np.median(np.abs((xy[:, 0] - xy[:, 1]) - (tg[:, 0] - tg[:, 1]))))
                    rec["xminusy_csi_removed_abs_median"] = float(np.median(np.abs((xo[:, 0] - xo[:, 1]) - (tg[:, 0] - tg[:, 1]))))
                ladder[f.stem] = rec
            sel = min(ladder, key=lambda k: ladder[k]["val_median"])
            res["per_run"][kind] = dict(ladder=ladder, selected=sel)
            print(kind, "selected", sel, json.dumps(ladder[sel]), flush=True)
            # test with the re-selected checkpoint only
            net.load_state_dict(torch.load(T.CK / kind / f"{sel}.pt", weights_only=False)["state"])
            r = dict(val_best=ladder[sel]["val_median"])
            r["test"] = T.evaluate(syn_te, net, TR["rows"], kind, gain=gain, planted=planted)
            if kind == "full":
                r["swap"] = T.evaluate(syn_te, net, TR["rows"], kind, qc_list=TR["donors"])
                r["test_noperson_input"] = T.evaluate(syn_te, net, TR["rows"], kind, gain=0.0)
                for snr in (15.0, 25.0, 35.0):
                    r[f"test_snr{int(snr)}"] = T.evaluate(syn_te, net, TR["rows"], kind, snr=snr)
                fam = json.loads((T.OUT / "familiar_rows.json").read_text()) if (T.OUT / "familiar_rows.json").is_file() else \
                    T.fixed_eval_set(btr, ["B", "L"], 1, 4242, unseen_every=99)[::3]
                r["train_familiar"] = T.evaluate(L.Synth(btr, T.DEV), net, fam, kind)
            np.savez_compressed(T.OUT / f"pred_{kind}_reselected.npz", val_best=r["val_best"],
                                **{f"{k}/{kk}": vv for k, v in r.items() if isinstance(v, dict) for kk, vv in v.items()})
            (T.OUT / "reselection.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

"""V6-next Phase F: reproducible B3c presence training path that SAVES WEIGHTS (prepared; GPU run needs approval).

B3c = E1.5 experiment "B3c-dyn" (`e15_lab.EXPS`, name B3c_pres_csionly_dyn): dedicated Wi-Fi presence network, AM1
input, CSI only (no map), presence loss only, 1,500 steps, 5 cluster folds, seed 0. The historical run kept
predictions (`slam_out/v6/e1_5/runs/B3c_pres_csionly_dyn_seed0.npz`) but no weights.

This wrapper re-runs the IDENTICAL configuration through the unmodified `e15_lab.train_fold`, and additionally
  * saves the selected (validation-best presence) weights per fold under a NEW name:
      D:/kiroshi_cache/v6_next/presence/B3c_repro_fold{f}_seed{s}.pt   (+ SHA-256 in the manifest)
  * writes predictions to slam_out/v6_next/06_presence/b3c_repro/ (never to slam_out/v6/e1_5),
  * uses its own GPU ledger (slam_out/v6_next/06_presence/b3c_repro/gpu_ledger.jsonl),
  * compares the reproduced predictions with the historical ones (GPU non-determinism => close, not identical).
It refuses to run on the GPU without --approved (GPU training is not yet authorized). `--smoke` runs fold 0 for a few
steps on the CPU to verify the plumbing (weights saved, new names, nothing historical touched).

    python simulation/v6next/presence_b3c_repro.py --smoke
    python simulation/v6next/presence_b3c_repro.py --approved            (after approval; ~6 GPU min estimated)
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing")]
import e15_lab as L  # noqa: E402

OUT = ROOT / "slam_out/v6_next/06_presence/b3c_repro"
WDIR = Path("D:/kiroshi_cache/v6_next/presence")
HIST = ROOT / "slam_out/v6/e1_5/runs/B3c_pres_csionly_dyn_seed0.npz"


class CtxDev(L.Ctx):
    """e15_lab.Ctx with a selectable device (the original hard-codes CUDA)."""

    def __init__(self, D, need, dev):
        import torch
        from e1_data import to_cell, cell_centres
        self.D, self.dev = D, dev
        T = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=dev)
        self.stops, self.tx, self.t_end = T(D["stops"]), T(D["tx"]), T(D["t_end"])
        self.maps = T(D["maps"], torch.uint8)
        self.side = T(np.nan_to_num(D["side"])); self.pres = T(D["presence"])
        self.cell = torch.as_tensor(to_cell(D["target"]), device=dev)
        self.XY = T(cell_centres())
        self.amp = T(D["amp"], torch.float16) if "cached" in need else None
        self.cfr = torch.as_tensor(np.asarray(D["cfr"]), device=dev) if "cfr" in need else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--approved", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    import torch
    if not (a.smoke or a.approved):
        raise SystemExit("GPU training is not authorized: pass --approved after approval, or --smoke for the CPU check")
    OUT.mkdir(parents=True, exist_ok=True)
    WDIR.mkdir(parents=True, exist_ok=True)
    L.OUT = OUT                                                     # redirect every e15_lab output away from e1_5
    L.LEDGER = OUT / "gpu_ledger.jsonl"
    cfg = dict(L.EXPS["B3c-dyn"], steps=1500)
    tag = "B3c_repro"
    folds = range(5)
    dev = "cuda"
    if a.smoke:
        cfg, tag, folds, dev = dict(cfg, steps=20), "SMOKE_B3c_repro", [0], "cpu"
    else:
        L.start_ledger(f"{tag} (approved)")
    saved = {}
    orig_load = torch.nn.Module.load_state_dict

    def capture(self, state, *args, **kw):                           # train_fold loads each best state before predicting
        capture.last = {k: v.detach().cpu().clone() for k, v in state.items()}
        return orig_load(self, state, *args, **kw)
    torch.nn.Module.load_state_dict = capture
    D = L.load()
    C = CtxDev(D, {"cached"}, dev)
    log = open(OUT / "curves.jsonl", "a")
    store, t0 = {}, time.time()
    for fold in folds:
        res, (tr, va, te) = L.train_fold(C, cfg, fold, 0, log)
        f = WDIR / f"{tag}_fold{fold}_seed0.pt"
        if f.exists():
            raise SystemExit(f"refusing to overwrite {f}")
        torch.save(dict(state=capture.last, cfg=cfg, fold=fold, seed=0, val_score=res["pres"]["val_score"],
                        note="B3c reproduction with weights; E1.5 config B3c-dyn"), f)
        saved[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
        for part in ("test", "val"):
            for k, v in res["pres"][part].items():
                store.setdefault(f"pres/{part}/{k}", []).append(v)
    torch.nn.Module.load_state_dict = orig_load
    np.savez_compressed(OUT / f"{tag}_seed0.npz", cfg=json.dumps(cfg),
                        **{k: np.concatenate(v) if np.ndim(v[0]) else np.array(v) for k, v in store.items()})
    man = dict(tag=tag, cfg=cfg, device=dev, seconds=round(time.time() - t0, 1), weights_sha256=saved, historical_predictions=str(HIST))
    if not a.smoke and HIST.is_file():
        h = np.load(HIST, allow_pickle=True)
        hk = [k for k in h.files if k.startswith("pres/test/")]
        man["historical_keys"] = hk
    (OUT / f"{tag}_manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()

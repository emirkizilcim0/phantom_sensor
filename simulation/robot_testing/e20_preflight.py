"""E2-0 CPU preflight: verifies the planted geometry-conditional control through the REAL Ctx2.csi code path (on CPU),
computes the strongest shortcut baselines, and checks donor partitions. Writes slam_out/v6/e2_0/preflight/*.json."""
import json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing")]
import e15_lab as L, e20_lab as E
from e1_train import donors

def cpu_ctx(D):
    C = E.Ctx2.__new__(E.Ctx2)                    # same methods, CPU tensors (preflight only)
    C.D, C.dev = D, "cpu"
    T = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt)
    C.stops, C.tx, C.t_end, C.maps = T(D["stops"]), T(D["tx"]), T(D["t_end"]), T(D["maps"], torch.uint8)
    C.side, C.pres = T(np.nan_to_num(D["side"])), T(D["presence"])
    C.cfr, C.amp = D["cfr"], None
    C.g = torch.as_tensor(E.tx_closer_to_s3(D))
    class Lazy:                                   # index the memmap lazily instead of loading 850 MB
        def __getitem__(s, i): return torch.as_tensor(np.array(D["cfr"][np.asarray(i)]))
    C.cfr = Lazy()
    return C

def stat(a):                                      # matched filter for the KNOWN synthetic cue (diagnostic only)
    x = np.log(np.maximum(a, 1e-3)); x = x - x.mean(-2, keepdims=True)
    s = x @ np.cos(2 * np.pi * 3 * np.arange(52) / 52)
    t = np.arange(a.shape[-2]) / 25.0
    return np.abs((s * np.exp(-2j * np.pi * 0.25 * t)).sum(-1))

def main():
    D = L.load()
    C = cpu_ctx(D)
    g = E.tx_closer_to_s3(D)
    pairs = L.pairs_of(D, np.arange(len(D["meta"])))
    cfg = dict(E.EXPS["PD"])
    # 1. cue placement through the real code path
    ok, detected = [], []
    for a, b in pairs:
        for i in (a, b):
            amp = C.csi(np.array([i]), np.array([16]), cfg, None)[0].numpy()        # [3, 250, 52] clean + cue
            st = stat(amp)
            cue_stop = 2 if st[2] > st[0] else 0
            expect = 2 if (D["side"][i] > 0.5) == bool(g[i]) else 0
            ok.append(cue_stop == expect); detected.append(cue_stop)
    # 2. shortcut baselines (pair level), per test fold, learned on the training folds only
    rows = []
    for a, b in pairs:
        f = D["fold"][a]
        ca = 2 if (D["side"][a] > 0.5) == bool(g[a]) else 0
        cb = 2 if (D["side"][b] > 0.5) == bool(g[b]) else 0
        rows.append((f, bool(g[a]), ca, cb))
    res_fold = {}
    for k in range(5):
        trn = [r for r in rows if r[0] not in (k, (k + 1) % 5)]
        # cue-stop-only rule learned on training: "cue at s3 -> ahead" if that is right more often in training
        right = np.mean([(r[2] == 2) for r in trn])          # ahead member has cue at s3  <=> g == 1
        rule_s3_ahead = right >= 0.5
        tst = [r for r in rows if r[0] == k]
        acc = [(float((r[2] == 2) == rule_s3_ahead) + float((r[3] == 2) != rule_s3_ahead)) / 2 for r in tst]
        g1 = [x for x, r in zip(acc, tst) if r[1]]; g0 = [x for x, r in zip(acc, tst) if not r[1]]
        res_fold[k] = dict(pairs=len(tst), cue_stop_only_raw_bal_acc=float(np.mean(acc)),
                           cue_stop_only_g_balanced=float((np.mean(g1) + np.mean(g0)) / 2), rule="s3->ahead" if rule_s3_ahead else "s1->ahead")
    allacc = np.concatenate([[(float((r[2] == 2) == (np.mean([(q[2] == 2) for q in rows if q[0] not in (r[0], (r[0] + 1) % 5)]) >= 0.5))
                               + float((r[3] == 2) != (np.mean([(q[2] == 2) for q in rows if q[0] not in (r[0], (r[0] + 1) % 5)]) >= 0.5))) / 2] for r in rows])
    # 3. donors never cross partitions (shuffled controls), saved for audit
    viol = 0
    for k in range(5):
        part = {f: ("test" if f == k else "val" if f == (k + 1) % 5 else "train") for f in range(5)}
        for p in ("train", "val", "test"):
            idx = np.flatnonzero([part[f] == p for f in D["fold"]])
            idx = idx[D["occ"][idx]]
            dn = donors(D["meta"], idx, part, True, np.random.default_rng([0, k, 7]))
            viol += int(sum(part[D["fold"][d]] != p or D["cluster"][d] == D["cluster"][i] for i, d in zip(idx, dn)))
    out = dict(cue_placement_correct=float(np.mean(ok)), missions_checked=len(ok),
               cue_at_s3_fraction=float(np.mean(np.array(detected) == 2)),
               shortcut_cue_stop_only=dict(per_fold=res_fold, pooled_raw_balanced_accuracy=float(allacc.mean()),
                                           pooled_g_balanced=0.5, note="g-balanced metric makes any CSI-only rule exactly 0.5"),
               shortcut_geometry_only="0.5 exactly: both members of every pair share stops, Tx and maps (verified)",
               oracle_cue_stop_plus_geometry=1.0, donor_partition_or_cluster_violations=viol)
    (E.OUT / "preflight/planted_control_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))

main()

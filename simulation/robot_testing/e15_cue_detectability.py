"""E1.5 debug (CPU): is the planted positive-control cue detectable after ESP32 impairment by a fixed matched filter?
If yes, the cross-room failure of P is a learning/optimization problem (shortcut: scene memorization), not missing signal.
Matched filter = projection of log-amplitude onto the known subcarrier pattern, Fourier component at 0.25 Hz.
This is a diagnostic of the SYNTHETIC cue only (not a localization method)."""
import json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing")]
import e15_lab as L

def stat(a, fs):
    T = a.shape[-2]
    x = np.log(np.maximum(a, 1e-3)); x = x - x.mean(-2, keepdims=True)
    pat = np.cos(2 * np.pi * 3 * np.arange(52) / 52)
    s = x @ pat
    t = np.arange(T) / fs
    return np.abs((s * np.exp(-2j * np.pi * 0.25 * t)).sum(-1))

def main():
    torch.set_num_threads(4)
    D = L.load()
    pairs = L.pairs_of(D, np.arange(len(D["meta"])))
    res = {}
    for depth in (0.0, 0.01):
        for fs in (100, 25):
            ok = []
            for a_i, b_i in pairs:
                S = {}
                for i in (a_i, b_i):
                    h = torch.as_tensor(np.array(D["cfr"][i]))
                    if depth:
                        w = 2 if D["side"][i] > 0.5 else 0
                        h[w] = L.add_cue(h[w], 1, depth, w)
                    g = torch.Generator().manual_seed(int(i) * 7 + 1)
                    a = L.impair_t(h, g).numpy()                          # [3, 1000, 52]
                    if fs == 25:
                        a = a.reshape(3, 250, 4, 52).mean(2)
                    st = stat(a, fs)
                    S[i] = np.log(st[2] / st[0])
                ok.append((float(S[a_i] > 0) + float(S[b_i] <= 0)) / 2)
            res[f"depth{depth}_fs{fs}"] = float(np.mean(ok))
            print(depth, fs, res[f"depth{depth}_fs{fs}"], flush=True)
    (L.OUT / "audit/cue_detectability.json").write_text(json.dumps(dict(note=__doc__, balanced_accuracy=res, pairs=len(pairs)), indent=1))

main()

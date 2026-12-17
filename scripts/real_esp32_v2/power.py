"""Monte-Carlo behaviour of the FROZEN decision rule (evaluate.decision) under the planned design, before real data.

Design per room: 8 positions x 12 occupied trials (2 activities x 2 routes x 3 blocks); positions are the resampling units
inside a room (packets, windows, retries are never units); 2 rooms; 4 swap pairs per room (12 matched swaps per position
-> 96 swapped trials per room, resampled by pair).
Generative assumptions (stated, not measured): baseline per-trial 2D error = |N(mu_p, sigma_t)| with position means
mu_p ~ N(2.5, 0.7) m; the CSI model's error = baseline - effect + N(0, sigma_m) per trial (clipped at 0.05 m);
swap: P(move toward donor) = 0.5 (no signal) or 0.5 + 0.25 * min(effect / 0.6, 1); mean shift = effect (m).
    python scripts/real_esp32_v2/pilot.py power [--sims 400]
"""
import argparse, json
from pathlib import Path
import numpy as np


def boot_ci(units, fn, rng, B=600):
    uc = np.unique(units); ix = {u: np.flatnonzero(units == u) for u in uc}
    bs = [fn(np.concatenate([ix[u] for u in rng.choice(uc, len(uc))])) for _ in range(B)]
    return np.percentile(bs, [2.5, 97.5])


def one_room(effect, sigma_t, sigma_m, rng):
    pos = np.repeat(np.arange(8), 12)
    mu = rng.normal(2.5, 0.7, 8).clip(0.5)[pos]
    base = np.abs(rng.normal(mu, sigma_t))
    model = np.clip(base - effect + rng.normal(0, sigma_m, len(base)), 0.05, None)
    est = np.median(base) - np.median(model)
    lo, hi = boot_ci(pos, lambda ix: np.median(base[ix]) - np.median(model[ix]), rng)
    pr = 0.5 + 0.25 * min(effect / 0.6, 1.0)
    pairs = np.repeat(np.arange(4), 24)
    toward = rng.random(96) < pr
    tlo, _ = boot_ci(pairs, lambda ix: toward[ix].mean(), rng)
    shift = max(effect, 0.0) + abs(rng.normal(0, 0.05))
    return dict(pass_=est >= 0.30 and lo > 0, no_gain=hi < 0.30, swap=toward.mean() > 0.5 and tlo > 0.5 and shift >= 0.25, est=est, hw=(hi - lo) / 2)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sims", type=int, default=400); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rng = np.random.default_rng(20261215)
    res = {}
    for sigma_t, sigma_m in ((0.6, 0.4), (1.0, 0.8)):
        for effect in (0.0, 0.3, 0.6, 1.0):
            pos_ = ng = inc = 0; hws = []
            for _ in range(a.sims):
                r = [one_room(effect, sigma_t, sigma_m, rng) for _ in range(2)]
                hws += [x["hw"] for x in r]
                if all(x["pass_"] and x["swap"] for x in r):
                    pos_ += 1
                elif all(x["no_gain"] for x in r):
                    ng += 1
                else:
                    inc += 1
            res[f"sigma_trial={sigma_t},sigma_model={sigma_m},effect={effect}"] = dict(
                P_positive=pos_ / a.sims, P_no_measurable_gain=ng / a.sims, P_inconclusive=inc / a.sims,
                median_CI_halfwidth_m=float(np.median(hws)))
            print(f"sigma_t={sigma_t} sigma_m={sigma_m} effect={effect:.1f} m: positive {pos_ / a.sims:.2f}  no-gain {ng / a.sims:.2f}  "
                  f"inconclusive {inc / a.sims:.2f}  (median per-room CI half-width {np.median(hws):.2f} m)", flush=True)
    out = Path(a.out) if a.out else Path(__file__).resolve().parents[2] / "docs/reports/real_esp32_pilot_2026-12-15/power_simulation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(note=__doc__.strip(), sims=a.sims, results=res), indent=1))


if __name__ == "__main__":
    main()

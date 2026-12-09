"""Fusion network variants on saved features (7 Dec 2026 evening): many small trainings, chosen on validation.

The fusion GRU trains in about 25 s once the presence / localization outputs are saved
(``train-fusion --feature-cache``), so seeds, widths, sequence lengths and mission counts can be tried in minutes.
Every variant is picked at its deployed operating point (its own nobody bias, validation false alarms <= 10%).
The best one is only a candidate: it must also beat the installed system on the unseen test runs.

    python -m models.fusion_sweep            # -> slam_out/fusion_sweep/<name>.pt, sweep.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from models.multi_person_nets import train_fusion

CACHE = "D:/kiroshi_cache/fusion_feats_v3.pkl"
OUT = Path("slam_out/fusion_sweep")
GRID = dict(missions=(60, 95), seed=(9, 1, 2), hidden=(48, 96), length=(200, 400))


def ensembles(groups):
    """Validation score of averaged-logit ensembles (each group: variant names), at their own chosen bias."""
    import pickle

    import torch
    from models.multi_person_nets import FusionMP, choose_bias, fusion_logits, fusion_validate
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, va = pickle.loads(Path(CACHE).read_bytes())
    out = {}
    for g in groups:
        lgs = None
        for name in g:
            f = torch.load(OUT / f"{name}.pt", map_location="cpu", weights_only=True)
            net = FusionMP(int(f.get("hidden", 48)))
            net.load_state_dict(f["weights"])
            one = fusion_logits(net.to(device).eval(), va, device)
            lgs = one if lgs is None else [a + b for a, b in zip(lgs, one)]
        lgs = [x / len(g) for x in lgs]
        bias = choose_bias(None, va, device, 0.10, lgs)
        q = fusion_validate(None, va, device, bias, lgs)
        out["+".join(g)] = dict({k: round(float(v), 4) for k, v in q.items()}, bias=bias)
        print(f"{'+'.join(g)} {json.dumps(out['+'.join(g)])}", flush=True, file=sys.stderr)
    return out


WEATHER = ("v_fog_light", "v_smoke_medium", "v_smoke_dense")
WEATHER_CACHE = "D:/kiroshi_cache/fusion_feats_val_weather.pkl"


def worst_condition(max_false=0.10):
    """v5 selection (slam_out/mp_v5/gate_rule.txt): every network's nobody bias chosen so validation false alarms stay
    <= max_false in EVERY condition (clear, harsh mix, fog, medium smoke, dense smoke), scored by the condition mean."""
    import pickle

    import numpy as np
    import torch
    from models.multi_person_nets import (FusionMP, fusion_logits, fusion_sequences, fusion_validate, load_net,
                                          load_set)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, va = pickle.loads(Path(CACHE).read_bytes())
    if not Path(WEATHER_CACHE).is_file():
        ms = load_set("validation", conditions=set(WEATHER), devices=0.35, extra_tags=WEATHER)
        assert len(ms) == 10 * len(WEATHER), f"expected 30 weather builds, found {len(ms)}"
        seqs = fusion_sequences(ms, load_net("presence").to(device), load_net("localization").to(device), device)
        Path(WEATHER_CACHE).write_bytes(pickle.dumps(seqs))
    va = va + pickle.loads(Path(WEATHER_CACHE).read_bytes())
    cond = [s[2].split(":")[-1] for s in va]
    groups = {c: [i for i, x in enumerate(cond) if x == c] for c in ("clear", "harsh0", *WEATHER)}
    assert all(len(g) == 10 for g in groups.values()), {c: len(g) for c, g in groups.items()}
    nets = {"v3": "slam_out/best_2026-12-07/v3/fusion_mp.pt", "v4": "slam_out/mp_v4/fusion_mp.pt"}
    nets.update({p.stem: str(p) for p in sorted(OUT.glob("m*_s*_h*_L*.pt"))})
    res = {}
    for name, path in nets.items():
        f = torch.load(path, map_location="cpu", weights_only=True)
        net = FusionMP(int(f.get("hidden", 48)))
        net.load_state_dict(f["weights"])
        lgs = fusion_logits(net.to(device).eval(), va, device)
        for bias in np.round(np.arange(-1.0, 4.01, 0.1), 2):
            per = {c: fusion_validate(None, [va[i] for i in g], device, bias, [lgs[i] for i in g])
                   for c, g in groups.items()}
            if max(q["false"] for q in per.values()) <= max_false:
                break
        sc = lambda q: 0.5 * (q["found"] + 1 - q["false"]) + 0.5 * q["count_when_present"]
        res[name] = dict(path=path, bias=float(bias), score=round(float(np.mean([sc(q) for q in per.values()])), 4),
                         per={c: {k: round(float(v), 4) for k, v in q.items()} for c, q in per.items()})
        print(f"{name:20s} bias {bias:+.1f} score {res[name]['score']:.4f} " + " ".join(
            f"{c}:{q['found']:.2f}/{q['false']:.2f}" for c, q in per.items()), flush=True, file=sys.stderr)
    best = max(res, key=lambda k: res[k]["score"])
    Path("slam_out/mp_v5").mkdir(parents=True, exist_ok=True)
    Path("slam_out/mp_v5/selection.json").write_text(json.dumps(dict(best=best, results=res), indent=1) + "\n")
    f = torch.load(res[best]["path"], map_location="cpu", weights_only=True)
    f["nobody_bias"] = res[best]["bias"]
    f["selection"] = "worst-condition validation (slam_out/mp_v5/gate_rule.txt)"
    torch.save(f, "slam_out/mp_v5/fusion_mp.pt")
    print(f"v5 = {best} at nobody bias {res[best]['bias']:+.1f} (score {res[best]['score']}) -> slam_out/mp_v5/fusion_mp.pt",
          file=sys.stderr)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "worst":
        worst_condition()
        return
    if len(sys.argv) > 1 and sys.argv[1] == "ensemble":
        groups = [a.split("+") for a in sys.argv[2:]]
        res = ensembles(groups)
        f = OUT / "ensembles.json"
        old = json.loads(f.read_text()) if f.is_file() else {}
        f.write_text(json.dumps(dict(old, **res), indent=1) + "\n")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    res_file = OUT / "sweep.json"
    res = json.loads(res_file.read_text()) if res_file.is_file() else {}
    for m, s, h, L in itertools.product(*GRID.values()):
        name = f"m{m}_s{s}_h{h}_L{L}"
        if name in res:
            continue
        args = argparse.Namespace(steps=3000, fusion_missions=m, fusion_seed=s, fusion_hidden=h, fusion_length=L,
                                  select="deployed", max_false=0.10, feature_cache=CACHE,
                                  fusion_out=str(OUT / f"{name}.pt"), presence_ck=None, localization_ck=None)
        buf = StringIO()
        with redirect_stdout(buf):
            train_fusion(args)
        log = buf.getvalue()
        (OUT / f"{name}.log").write_text(log)
        best = max((json.loads(x) for x in re.findall(r"validation (\{.*\})", log)), key=lambda q: q["score"])
        res[name] = best
        res_file.write_text(json.dumps(res, indent=1) + "\n")
        print(f"{name:22s} " + json.dumps(best), flush=True, file=sys.stderr)
    top = sorted(res.items(), key=lambda kv: -kv[1]["score"])[:5]
    print("best:", json.dumps(top, indent=1), file=sys.stderr)


if __name__ == "__main__":
    main()

"""RF-0 / RF-1 analysis (CPU). Frozen gate (CLAUDE_REVIEW.md section 4): isolated on-axis shadow 5-25 dB AND non-zero
paths behind the body (diffraction on, the configuration a candidate would use). -> slam_out/v6/body_rf/RF_RESULTS.json"""
import json
from pathlib import Path
import numpy as np
OUT = Path(__file__).resolve().parents[2] / "slam_out/v6/body_rf"
rows = [json.loads(l) for f in sorted(OUT.glob("rf_*.jsonl")) if f.name.startswith("rf_") for l in open(f)]
key = lambda r: (r["diffraction"], r["rays"], r["seed"], r.get("rx_offset_m"))
empty = {key(r): r for r in rows if r["body"] == "EMPTY" and r.get("setting") == "through" and r["ok"]}
empty_bi = {r["diffraction"]: r for r in rows if r["body"] == "EMPTY" and r.get("setting") == "bistatic reflection" and r["ok"]}
res = dict(rf0=[r for r in rows if r["stage"] == "RF-0"], shadow={}, reflection={}, gate={}, timing={})
for r in rows:
    if r["stage"] != "RF-1" or r["body"] == "EMPTY" or not r["ok"]:
        continue
    if r["setting"] == "through":
        e = empty.get(key(r))
        sh = None if (e is None or r["coherent_db"] is None) else round(e["coherent_db"] - r["coherent_db"], 2)
        shp = None if (e is None or r["power_sum_db"] is None) else round(e["power_sum_db"] - r["power_sum_db"], 2)
        res["shadow"].setdefault(f'{r["body"]}|yaw{r["yaw"]}|diff{int(r["diffraction"])}', []).append(dict(
            rays=r["rays"], seed=r["seed"], rx_offset_m=r["rx_offset_m"], paths=r["paths"], los=r["los_paths"],
            diffracted=r["diffracted_paths"], touching=r["touching_paths"], shadow_coherent_db=sh, shadow_power_sum_db=shp,
            zero_paths=r["paths"] == 0, seconds=r["seconds"]))
    else:
        e = empty_bi.get(r["diffraction"])
        res["reflection"][f'{r["body"]}|yaw{r["yaw"]}|diff{int(r["diffraction"])}'] = dict(
            body_path_power_sum_db=r["body_path_power_sum_db"], body_path_coherent_db=r["body_path_coherent_db"],
            body_paths=r["touching_paths"], los_paths=r["los_paths"], total_power_sum_db=r["power_sum_db"],
            empty_total_power_sum_db=None if e is None else e["power_sum_db"])
    res["timing"].setdefault(r["body"], []).append(r["seconds"])
# gate: diffraction ON, on-axis (offset 0), both yaws, 1M seed 1 and 4M seeds 1/101
for name, lst in res["shadow"].items():
    body, yaw, diff = name.split("|")
    on = [x for x in lst if x["rx_offset_m"] == 0.0]
    vals = [x["shadow_coherent_db"] for x in on] + [x["shadow_power_sum_db"] for x in on]     # BOTH definitions must pass
    zero = any(x["zero_paths"] for x in on)
    res["gate"][name] = dict(on_axis_shadow_coherent_db={f'{x["rays"] // 1000000}M s{x["seed"]}': x["shadow_coherent_db"] for x in on},
                             on_axis_shadow_power_sum_db={f'{x["rays"] // 1000000}M s{x["seed"]}': x["shadow_power_sum_db"] for x in on},
                             zero_paths_on_axis=zero,
                             pass_5_25dB=bool(on and not zero and all(v is not None and 5 <= v <= 25 for v in vals)))
cand = {}
for name, gt in res["gate"].items():
    body, yaw, diff = name.split("|")
    cand.setdefault((body, diff), []).append(gt["pass_5_25dB"])
res["candidate_gate_both_yaws"] = {f"{b}|{d}": bool(all(v) and len(v) == 2) for (b, d), v in cand.items()}
res["timing"] = {k: dict(median_s=float(np.median(v)), max_s=float(np.max(v)), n=len(v)) for k, v in res["timing"].items()}
(OUT / "RF_RESULTS.json").write_text(json.dumps(res, indent=1))
for k, v in res["gate"].items():
    print(k, v["on_axis_shadow_coherent_db"], v["on_axis_shadow_power_sum_db"], "zero" if v["zero_paths_on_axis"] else "", "PASS" if v["pass_5_25dB"] else "fail")
print(res["candidate_gate_both_yaws"])
print()
for k, v in res["reflection"].items():
    print("REFL", k, v)
print()
for r in res["rf0"]:
    if r.get("setting") == "room":
        print("ROOM", r["body"], "diff", r["diffraction"], "ok", r["ok"], r.get("paths_per_trace"), r.get("touching_per_trace"), r.get("power_db"), r.get("human_objects"), r.get("seconds"), r.get("error", "")[:200])
print(json.dumps(res["timing"]))

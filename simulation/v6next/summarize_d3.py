"""Summarize the D3 synthetic physical-cue control runs into one table (CPU).
    python simulation/v6next/summarize_d3.py -> slam_out/v6_next/05_localization/d3_synth/D3_SUMMARY.md + .json"""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "slam_out/v6_next/05_localization/d3_synth"
rows = []
for f in sorted(D.glob("*/result.json")):
    if f.parent.name.startswith("smoke"):
        continue
    r = json.loads(f.read_text())
    c = r["config"]
    t = r["test_unseen_clusters"]
    h = r.get("heldout_positions_train_rooms", {})
    curves = [json.loads(l) for l in (f.parent / "curves.jsonl").read_text().splitlines()]
    best = min(curves, key=lambda x: x["val_median"])
    rows.append(dict(tag=c["tag"], model=c["kind"], P=c["P"], level=c["level"], use_csi=c["use_csi"],
                     person_dB=round(c["person_dynamic_level_dB"]["median"], 1), best_step=best["step"],
                     L3_median=t["full"]["median"], L3_csi_removed=t["csi_removed"]["median"], L3_map_removed=t["map_removed"]["median"],
                     L3_within1=t["full"]["within_1"], L3_within2=t["full"]["within_2"],
                     L3_swap_toward=t["swap"]["toward_donor"], L3_swap_shift=t["swap"]["mean_shift_m"], L3_swap_sep=t["swap"]["mean_true_separation_m"],
                     L2_median=h.get("full", {}).get("median"), L2_csi_removed=h.get("csi_removed", {}).get("median"),
                     prior_oracle_side=r["baselines_test"]["train_prior_per_hidden_side_ORACLE_SIDE"]["median"],
                     route_centre=r["baselines_test"]["route_centre"]["median"], n_test=t["full"]["n"]))
(D / "D3_SUMMARY.json").write_text(json.dumps(rows, indent=1))
hdr = "| run | model | P | level (person dB) | best step | L3 median | L3 CSI removed | L3 map removed | L3 <1 m | L3 <2 m | swap toward donor | swap shift (sep) | L2 median | L2 CSI removed | side prior | route centre |"
lines = [hdr, "|" + "---|" * 16]
f2 = lambda v: "—" if v is None else f"{v:.2f}"
for r in rows:
    lines.append(f"| {r['tag']} | {r['model']} | {r['P']} | {r['level']} ({r['person_dB']}) | {r['best_step']} | {f2(r['L3_median'])} | {f2(r['L3_csi_removed'])} | "
                 f"{f2(r['L3_map_removed'])} | {r['L3_within1']:.2f} | {r['L3_within2']:.2f} | {r['L3_swap_toward']:.2f} | {r['L3_swap_shift']:.2f} ({r['L3_swap_sep']:.1f}) | "
                 f"{f2(r['L2_median'])} | {f2(r['L2_csi_removed'])} | {r['prior_oracle_side']:.2f} | {r['route_centre']:.2f} |")
(D / "D3_SUMMARY.md").write_text("# D3 synthetic physical-cue control (CPU)\n\nTest = unseen room clusters (E1 fold 0, Level 3); L2 = held-out positions in training rooms. Errors in metres (median). 'CSI removed' / 'map removed' = the same trained network with that input ablated at evaluation.\n\n" + "\n".join(lines) + "\n")
print("\n".join(lines))

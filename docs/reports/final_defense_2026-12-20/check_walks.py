"""Reproduce the descriptive Transfer 31 table from the preserved walk rows."""
import csv
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
with (root / "walks.csv").open(encoding="utf-8-sig", newline="") as fh:
    rows = list(csv.DictReader(fh))
assert len(rows) == len({(r["split"], r["name"], r["walk"]) for r in rows}) == 432
for split, buildings in [("test", 36), ("matched", 18)]:
    group = [r for r in rows if r["split"] == split]
    assert len(group) == 8 * buildings and len(set(r["name"] for r in group)) == buildings
    assert all(float(r["keep_m"]) == float(r["policy_m"]) for r in group)
    print(split, {key:sum(int(r[key]) for r in group) for key in ("current_hit","keep","listen","policy")})
    for flag in ("1", "0"):
        errors = [float(r["keep_m"]) for r in group if r["keep"] == flag]
        print("inside" if flag == "1" else "outside", len(errors), "under 2 m",
              sum(d < 2 for d in errors), "over 6 m", sum(d > 6 for d in errors),
              "median m", round(median(errors), 2))
    for before, after, label in [("0","1","rescued"),("1","0","harmed")]:
        print(label, sum(r["keep"] == before and r["policy"] == after for r in group))

"""Applies slam_out/directional/pass_rule.txt to D:/kiroshi_cache/directional/study.json (11 Dec 2026)."""
import json
from pathlib import Path

import numpy as np

H = np.deg2rad(np.arange(0, 360, 15))
rows = json.loads(Path("D:/kiroshi_cache/directional/study.json").read_text())
diff = lambda a, b: np.rad2deg(np.abs(np.angle(np.exp(1j * (a - b)))))


def peaks(e, min_sep_deg=60):
    """Local maxima of the circular profile, strongest first, at least 60 deg apart, above 2x the median."""
    e = np.asarray(e)
    idx = [i for i in range(len(e)) if e[i] >= e[i - 1] and e[i] >= e[(i + 1) % len(e)] and e[i] > 2 * np.median(e)]
    out = []
    for i in sorted(idx, key=lambda i: -e[i]):
        if all(diff(H[i], H[j]) >= min_sep_deg for j in out):
            out.append(i)
    return out


hid, tx_ok, person_ok, rand, near_err = [], [], [], [], []
two_total = two_both = 0
for r in rows:
    e = np.asarray(r["energy"])
    best = H[int(np.argmax(e))]
    hidden = [p for p in r["people"] if p["hidden"] and p["dist"] <= 6.0]
    for p in hidden:
        err = diff(best, p["bearing"])
        person_ok.append(err <= 45)
        tx_ok.append(diff(r["tx_bearing"], p["bearing"]) <= 45)
        near_err.append(err)
    present = [p for p in r["people"] if p["dist"] <= 6.0]
    if len(present) >= 2:
        for i in range(len(present)):
            for j in range(i + 1, len(present)):
                if diff(present[i]["bearing"], present[j]["bearing"]) >= 60:
                    two_total += 1
                    pk = [H[k] for k in peaks(e)[:3]]
                    got = lambda b: any(diff(x, b) <= 45 for x in pk)
                    two_both += int(got(present[i]["bearing"]) and got(present[j]["bearing"]))
n = len(person_ok)
r1 = n and np.mean(person_ok) >= 0.60
r2 = n and np.mean(person_ok) - np.mean(tx_ok) >= 0.15
r3 = two_total and two_both / two_total >= 0.40
print(f"stops simulated: {len(rows)}; hidden people within 6 m: {n}")
if n:
    print(f"1. strongest heading within 45 deg of the hidden person: {np.mean(person_ok):.0%} (need >= 60%, chance 25%): {'PASS' if r1 else 'FAIL'}")
    print(f"   median direction error {np.median(near_err):.0f} deg")
    print(f"2. 'point at the transmitter' within 45 deg: {np.mean(tx_ok):.0%} (need >= 15 points less): {'PASS' if r2 else 'FAIL'}")
print(f"3. two people >= 60 deg apart, both found: {two_both}/{two_total}"
      f"{f' = {two_both / two_total:.0%}' if two_total else ''} (need >= 40%): {'PASS' if r3 else ('FAIL' if two_total else 'no cases')}")
print("GO: retrain with the directional receiver" if (r1 and r2 and (r3 or not two_total)) else "NO-GO: keep today's system")

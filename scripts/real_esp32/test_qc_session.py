"""Synthetic regression tests for the fail-closed qc_session.py (CPU).   python scripts/real_esp32/test_qc_session.py

Builds complete synthetic trials (raw ESP32 rows in the 'espressif' layout, 5.5 Hz LiDAR scans of a corridor whose
lower wall hides the person, events) and checks that every required failure mode is rejected and valid sessions pass.
"""
import json, shutil, sys, tempfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import qc_session as Q  # noqa: E402

SUB = list(range(6, 32)) + list(range(33, 59))
ROOM = dict(stops_route=dict(s1=[-1.2, 0.0], c=[0.0, 0.0], s3=[1.2, 0.0]),
            positions_route=dict(P1=[1.0, -3.0]), tx_route=dict(TX1=[3.0, 1.0]))


def corridor_scan(person_start=None):
    """Static robot at the start-frame origin; corridor walls at y = +-1.5, ends x = -3 / 9. Clockwise angles."""
    ang = np.arange(360, dtype=float)
    th = np.radians(360.0 - ang)
    c, s = np.cos(th), np.sin(th)
    with np.errstate(divide="ignore", invalid="ignore"):
        cand = [np.where(s > 0, 1.5 / s, np.inf), np.where(s < 0, -1.5 / s, np.inf),
                np.where(c > 0, 9.0 / c, np.inf), np.where(c < 0, -3.0 / c, np.inf)]
    r = np.min(cand, axis=0)
    if person_start is not None:                                     # a VISIBLE person (no wall in between)
        px, py = person_start
        d = np.hypot(px, py)
        a0 = (360.0 - np.degrees(np.arctan2(py, px))) % 360
        for k in range(-4, 5):
            r[int(round(a0 + k)) % 360] = d
    return ang, np.minimum(r, 11.0) * 1000.0


def make(folder, kind="occupied", lidar=True, target=True, events="ok", visible=False, gap=False, layout_ok=True,
         drive_marker=True):
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    t0, rows, ts, ev = 1000.0, [], [], []
    wins = [(t0 + 14 * w, t0 + 14 * w + 10.0) for w in range(3)]
    tt = np.arange(t0 - 2.0, wins[-1][1] + 2.0, 0.01)                # packets also during driving (100 Hz)
    for t in tt:
        if gap and wins[1][0] + 4.0 <= t < wins[1][0] + 4.3:
            continue
        inside = any(a <= t < b for a, b in wins)
        r = np.zeros(128, np.int16)
        k = np.array(SUB)
        mag = 13 if inside else 99                                    # driving packets carry a marker value
        r[2 * k + 1] = (mag + rng.integers(-1, 2, len(k))).astype(np.int16)
        r[2 * k] = rng.integers(-2, 3, len(k)).astype(np.int16)
        if not layout_ok:
            r = np.roll(r, 1)                                         # one byte off (legacy) -> null bytes non-zero
            r[0:12] = 5
        rows.append(r); ts.append(t)
    np.savez_compressed(folder / "csi_raw.npz", t=np.array(ts), raw=np.stack(rows), row_len=np.full(len(rows), 128))
    for i, (a, b) in enumerate(wins):
        ev += [dict(t=a, key="s"), dict(t=b, key="e")]
        if drive_marker and i < 2:
            ev.append(dict(t=b + 0.5, key="d"))
    ev.append(dict(t=wins[-1][1] + 1, key="q"))
    if events == "two_windows":
        ev = [e for e in ev if not (e["t"] in (wins[2][0], wins[2][1]))]
    elif events == "aborted":
        ev.insert(-1, dict(t=wins[-1][1] + 0.5, key="x"))
    elif events == "drive_inside":
        ev.append(dict(t=wins[1][0] + 3.0, key="d")); ev.sort(key=lambda e: e["t"])
    elif events == "unfinished":
        ev = ev[:-1]
    if lidar:
        st = np.arange(t0 - 2.0, wins[-1][1] + 2.0, 1 / 5.5)
        pstart = Q.route_to_start(ROOM["positions_route"]["P1"], ROOM)
        scans = [corridor_scan(pstart if visible else None) for _ in st]
        np.savez_compressed(folder / "lidar_raw.npz", t=st, angles_deg=np.array([s[0] for s in scans], dtype=object),
                            dists_mm=np.array([s[1] for s in scans], dtype=object))
    room = json.loads(json.dumps(ROOM))
    if not target:
        room["positions_route"] = {}
    trial = dict(trial="T001", kind=kind, position="P1" if kind == "occupied" else "-")
    (folder / "session.json").write_text(json.dumps(dict(trial=trial, room_geometry=room)))
    (folder / "events.json").write_text(json.dumps(ev))
    return folder


CASES = [  # name, kwargs, expected pass, a check that must be False
    ("valid occupied", dict(), True, None),
    ("valid empty", dict(kind="empty"), True, None),
    ("missing LiDAR", dict(lidar=False), False, "lidar_coverage"),
    ("missing target coordinates", dict(target=False), False, "target_coordinates"),
    ("only two windows", dict(events="two_windows"), False, "events"),
    ("aborted trial", dict(events="aborted"), False, "events"),
    ("unfinished trial", dict(events="unfinished"), False, "events"),
    ("driving mark inside a window", dict(events="drive_inside"), False, "events"),
    ("visible human", dict(visible=True), False, "never_seen_every_scan"),
    ("0.3 s packet gap", dict(gap=True), False, "packet_coverage"),
    ("invalid (legacy) layout", dict(layout_ok=False), False, "csi_layout"),
]


def main():
    tmp = Path(tempfile.mkdtemp(prefix="qc_tests_"))
    results, bad = [], 0
    try:
        for i, (name, kw, exp, chk) in enumerate(CASES):
            r = Q.qc(make(tmp / f"case{i}", **kw))
            good = (r["pass"] == exp) and (chk is None or r["checks"].get(chk) is False)
            extra = ""
            if exp and r["pass"]:                                    # driving packets must not enter the windows
                w = np.load(tmp / f"case{i}" / "windows.npz")["cfr"]
                good = good and float(np.abs(w).max()) < 50
                extra = f" max |CSI| in windows {np.abs(w).max():.1f} (driving marker 99 excluded)"
            bad += not good
            results.append(dict(case=name, expected_pass=exp, got_pass=r["pass"], failed_checks=[k for k, v in r["checks"].items() if not v], ok=good))
            print(f"{'OK  ' if good else 'FAIL'} {name}: pass={r['pass']} failed={[k for k, v in r['checks'].items() if not v]}{extra}", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    out = HERE.parents[1] / "slam_out/v6/e2_pilots/qc_regression_tests.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(all_ok=bad == 0, results=results), indent=1))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

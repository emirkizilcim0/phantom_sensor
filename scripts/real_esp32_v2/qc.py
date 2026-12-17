"""Pilot v2 quality control for ONE attempt (fail-closed; raw data never modified).

    python -m scripts.real_esp32_v2.qc --study D:/kiroshi_study_v2 --room R01 --attempt T007__a01__20261220T101500

Writes qc/<room>/<attempt>.json, appends qc/<room>/ledger.jsonl, and ONLY on PASS writes processed/<room>/<attempt>.npz
(stale processed files of a failing attempt are removed). Every check below must pass; anything missing, unparseable or
unverifiable FAILS. Thresholds (frozen with the protocol):
  raw        RAW_SHA256.json matches; room.json SHA-256 equals the plan's
  metadata   planned trial, known kind; occupied -> valid mark P1..P8 + activity; negatives -> no mark
  events     optional 'b' first; exactly 3 windows strictly ordered s<e; 9.5-10.5 s each; no 'x'; last key 'q';
             no 'd'/'t' inside a window
  CSI        host times finite and non-decreasing; layout self-test passes; >= 99% of in-window lines parse with 128 values
             (and header len == 128 when present); null-subcarrier bytes zero in > 95% of rows; channel == room channel when
             logged; ESP32 local_timestamp increasing with median step 5-20 ms when logged
  coverage   per window, ONLY in-window packets: >= 80 Hz, max gap (incl. edges) <= 0.10 s, every 1 s bin >= 60 packets.
             The 1000-sample 100 Hz grid uses in-window previous-packet hold (gaps <= 0.10 s by the rule above).
  LiDAR      mission span (first..last event): >= 4.5 scans/s, no inter-scan gap > 0.273 s (1.5 periods = possible drop),
             no logged reader error/reconnect inside the span, >= 100 measurements per scan
  poses      ScanMatchingSlam over all scans (odometry if logged): no jump > 0.25 m or 15 deg between scans; during each
             window displacement < 0.05 m and heading range < 3 deg; window k mean pose within 0.30 m of planned stop k
  visibility occupied: on EVERY scan of the mission span, fewer than 3 returns within 0.35 m of the hidden mark
"""
from __future__ import annotations

import argparse, gzip, json, sys, time
from pathlib import Path
import numpy as np

from .common import (KINDS, ACTIVITIES, ROUTES, NULL_BYTES, GRID, CELL, parse_line, to_complex, layout_self_test, read_json,
                     sha256_file, sha256_json, start_from_route, route_from_start, planned_stops)

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "slam")]


def parse_windows(events):
    probs, wins, start = [], [], None
    keys = [e["key"] for e in events]
    if "x" in keys:
        probs.append("attempt aborted ('x')")
    if not keys or keys[-1] != "q":
        probs.append("attempt not finished with 'q'")
    for e in events:
        k, t = e["key"], e["t"]
        if k == "s":
            if start is not None:
                probs.append("'s' while listening")
            start = t
        elif k == "e":
            if start is None:
                probs.append("'e' without 's'")
            else:
                wins.append((start, t)); start = None
        elif k in ("d", "t") and start is not None:
            probs.append(f"'{k}' inside a listening window")
    if start is not None:
        probs.append("window never closed")
    if len(wins) != 3:
        probs.append(f"{len(wins)} windows (need 3)")
    if any(b <= a for a, b in wins) or any(wins[i][1] > wins[i + 1][0] for i in range(len(wins) - 1)):
        probs.append("windows not strictly ordered")
    if any(not 9.5 <= b - a <= 10.5 for a, b in wins):
        probs.append("window duration outside 9.5-10.5 s")
    return wins, probs


def causal_maps(poses, scans, ts, wins, leg):
    """[3 stops, 3 channels (occ, free, unknown), GRID, GRID] in the ROUTE frame from scans up to each window end."""
    free = np.zeros((GRID, GRID), np.int32); hit = np.zeros((GRID, GRID), np.int32)
    steps = np.arange(0.12, 12.0, CELL * 0.5)

    def idx(q):
        i, j = np.floor(q[:, 1] / CELL + GRID / 2).astype(int), np.floor(q[:, 0] / CELL + GRID / 2).astype(int)
        ok = (i >= 0) & (i < GRID) & (j >= 0) & (j < GRID)
        return i[ok], j[ok]
    out, k = [], 0
    for _, b in wins:
        while k < len(ts) and ts[k] <= b:
            x, y, th = poses[k]
            ang = th + np.radians(360.0 - np.asarray(scans[0][k], float))
            r = np.asarray(scans[1][k], float) / 1000.0
            good = (r > 0.1) & (r < 11.9)
            ang, r = ang[good], r[good]
            m = steps[:, None] < r[None]
            px = (x + steps[:, None] * np.cos(ang)[None])[m]; py = (y + steps[:, None] * np.sin(ang)[None])[m]
            np.add.at(free, idx(route_from_start(np.c_[px, py], leg)), 1)
            np.add.at(hit, idx(route_from_start(np.c_[x + r * np.cos(ang), y + r * np.sin(ang)], leg)), 1)
            k += 1
        occ = (hit >= 1) & (hit * 3 >= free)
        fr = (free > 0) & ~occ
        out.append(np.stack([occ, fr, ~(occ | fr)]).astype(np.uint8))
    return np.stack(out)


def qc(study, room_id, attempt):
    study = Path(study)
    folder = study / "raw" / room_id / attempt
    R = dict(attempt=attempt, room=room_id, checked=time.strftime("%Y-%m-%d %H:%M:%S"), checks={}, problems=[], values={})

    def fail(name, msg):
        R["checks"][name] = False; R["problems"].append(f"{name}: {msg}")

    def ok(name):
        R["checks"].setdefault(name, True)
    processed = study / "processed" / room_id / f"{attempt}.npz"
    try:
        meta = read_json(folder / "session.json"); events = read_json(folder / "events.json")
        lidar_log = read_json(folder / "lidar_log.json"); hashes = read_json(folder / "RAW_SHA256.json")
        room = read_json(study / "rooms" / room_id / "room.json"); plan = read_json(study / "rooms" / room_id / "plan.json")
        L = np.load(folder / "lidar_scans.npz", allow_pickle=True)
        with gzip.open(folder / "csi_raw.txt.gz", "rt", encoding="utf-8") as g:
            raw_lines = [ln.rstrip("\n").split("\t", 1) for ln in g]
    except Exception as exc:
        fail("files", repr(exc)); return finish(study, room_id, R, processed, None)
    ok("files")
    for name, h in hashes.items():
        if sha256_file(folder / name) != h:
            fail("raw_integrity", f"{name} hash mismatch")
    ok("raw_integrity")
    if sha256_json(room) != plan["room_sha256"] or meta.get("plan_sha256") != plan["plan_sha256"]:
        fail("plan_room_hash", "room.json or plan changed since planning")
    ok("plan_room_hash")
    trial = meta.get("trial", {})
    R["trial"] = trial.get("trial")
    planned = next((t for t in plan["trials"] if t["trial"] == trial.get("trial")), None)
    if planned is None or planned != trial:
        fail("metadata", "trial not in plan or differs from plan")
    kind = trial.get("kind")
    if kind not in KINDS or trial.get("route") not in ROUTES:
        fail("metadata", f"unknown kind/route {kind}/{trial.get('route')}")
    if kind == "occupied" and (trial.get("position") not in room["positions_route"] or trial.get("activity") not in ACTIVITIES):
        fail("metadata", "occupied trial without a valid mark/activity")
    if kind != "occupied" and trial.get("position") is not None:
        fail("metadata", "negative trial with a mark")
    ok("metadata")
    wins, probs = parse_windows(events)
    for p in probs:
        fail("events", p)
    ok("events")
    R["values"]["windows_s"] = [round(b - a, 3) for a, b in wins]
    # ---------------- CSI
    try:
        t = np.array([float(x[0]) for x in raw_lines])
    except Exception:
        fail("csi_timestamps", "unparseable host timestamp"); t = np.zeros(0)
    if len(t) == 0 or not np.isfinite(t).all() or (np.diff(t) < 0).any():
        fail("csi_timestamps", "host times empty, non-finite or unsorted")
    ok("csi_timestamps")
    if not layout_self_test():
        fail("csi_layout", "I/Q fixture self-test failed")
    parsed = [parse_line(x[1]) if len(x) == 2 else None for x in raw_lines]
    inwin = np.zeros(len(t), bool)
    for a, b in wins:
        inwin |= (t >= a) & (t < b)
    good = np.array([p is not None and p["n"] == 128 and (p.get("len") in (None, 128)) for p in parsed], bool)
    if inwin.any() and good[inwin].mean() < 0.99:
        fail("csi_rows", f"only {good[inwin].mean():.3f} of in-window lines valid 128-value rows")
    ok("csi_rows")
    rows = np.array([parsed[i]["data"] for i in np.flatnonzero(good)], np.int16) if good.any() else np.zeros((0, 128), np.int16)
    tg = t[good]
    if len(rows):
        z = float((rows[:, NULL_BYTES] == 0).mean())
        R["values"]["null_byte_zero_fraction"] = z
        if z <= 0.95:
            fail("csi_layout", f"null-subcarrier bytes non-zero ({z:.3f}): layout rejected")
    ok("csi_layout")
    ch = [parsed[i].get("channel") for i in np.flatnonzero(good) if parsed[i].get("channel") is not None]
    if ch and room.get("channel") is not None and any(c != room["channel"] for c in ch):
        fail("csi_header", f"channel {sorted(set(ch))} != room channel {room['channel']}")
    lts = np.array([parsed[i].get("local_timestamp") for i in np.flatnonzero(good & inwin) if parsed[i].get("local_timestamp") is not None], float)
    if len(lts) > 10:
        d = np.diff(lts)
        R["values"]["esp_local_step_us_median"] = float(np.median(d))
        if not (5000 <= np.median(d) <= 20000) or (d[np.abs(d) < 1e8] <= 0).mean() > 0.01:
            fail("csi_header", f"ESP32 timestamps irregular (median step {np.median(d):.0f} us)")
    ok("csi_header")
    W, cov = [], []
    H = np.stack([to_complex(r) for r in rows]) if len(rows) else np.zeros((0, 52), np.complex64)
    for a, b in wins:
        m = (tg >= a) & (tg < b)
        tw = tg[m]
        c = dict(packets=int(m.sum()), rate_hz=float(m.sum() / max(b - a, 1e-6)),
                 max_gap_s=float(np.max(np.diff(np.r_[a, tw, b]))) if len(tw) else 1e9,
                 min_per_1s=int(min(((tw >= a + k) & (tw < a + k + 1)).sum() for k in range(int(b - a)))) if len(tw) else 0)
        cov.append(c)
        if c["rate_hz"] < 80 or c["max_gap_s"] > 0.10 or c["min_per_1s"] < 60:
            fail("csi_coverage", f"window {a:.2f}: {c}")
        if len(tw):
            j = np.clip(np.searchsorted(tw, a + np.arange(1000) / 100.0, side="right") - 1, 0, len(tw) - 1)
            W.append(H[m][j])
    R["values"]["coverage"] = cov
    ok("csi_coverage")
    # ---------------- LiDAR timing / loss accounting
    ts = L["t"].astype(float)
    if len(events) and len(ts):
        span = (events[0]["t"], events[-1]["t"])
        sm = (ts >= span[0]) & (ts <= span[1])
        gaps = np.diff(np.r_[span[0], ts[sm], span[1]])
        rate = sm.sum() / max(span[1] - span[0], 1e-6)
        errs = [e for e in lidar_log if e["kind"] == "error_reconnect" and span[0] <= e["t"] <= span[1]]
        R["values"].update(lidar_scans_in_span=int(sm.sum()), lidar_rate_hz=float(rate), lidar_max_gap_s=float(gaps.max()),
                           lidar_possible_drops=int((gaps > 1.5 / 5.5).sum()), lidar_errors_in_span=len(errs))
        if rate < 4.5 or (gaps > 1.5 / 5.5).any() or errs or (L["n_meas"][sm] < 100).any() or (np.diff(ts) <= 0).any():
            fail("lidar", f"rate {rate:.2f}, max gap {gaps.max():.3f} s, errors {len(errs)}")
    else:
        fail("lidar", "no scans or events")
    ok("lidar")
    # ---------------- poses (SLAM), stop verification, visibility
    poses = None
    if R["checks"].get("lidar"):
        try:
            from scan_matching_slam import ScanMatchingSlam
            slam = ScanMatchingSlam()
            od = np.load(folder / "odom.npz") if (folder / "odom.npz").is_file() else None
            last, poses = None, []
            for k in range(len(ts)):
                o = (0.0, 0.0)
                if od is not None:
                    j = np.searchsorted(od["t"], ts[k]) - 1
                    if j >= 0:
                        cur = (od["distance_mm"][j], od["heading_deg"][j])
                        o = (0.0, 0.0) if last is None else (cur[0] - last[0], cur[1] - last[1]); last = cur
                poses.append(slam.update(np.asarray(L["angles"][k], float), np.asarray(L["dists"][k], float), o))
            poses = np.array(poses)
            step = np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1)
            turn = np.degrees(np.abs((np.diff(poses[:, 2]) + np.pi) % (2 * np.pi) - np.pi))
            if (step > 0.25).any() or (turn > 15).any():
                fail("tracking", f"pose jump {step.max():.2f} m / {turn.max():.1f} deg")
            ok("tracking")
            leg = float(room["leg_m"])
            plan_stops = planned_stops(trial["route"], leg)
            stops = []
            for wi, (a, b) in enumerate(wins):
                m = (ts >= a) & (ts <= b)
                if m.sum() < 3:
                    fail("stops", f"window {wi} has < 3 scans"); continue
                p = poses[m]
                disp = np.linalg.norm(p[:, :2] - p[:1, :2], axis=1).max()
                hr = np.degrees(np.ptp(np.unwrap(p[:, 2])))
                if disp > 0.05 or hr > 3:
                    fail("stops", f"robot not still in window {wi} ({disp:.3f} m, {hr:.1f} deg)")
                mean = np.r_[route_from_start(p[:, :2].mean(0), leg), np.angle(np.exp(1j * p[:, 2]).mean())]
                stops.append(mean)
                if np.linalg.norm(mean[:2] - plan_stops[wi]) > 0.30:
                    fail("stops", f"window {wi} at {np.round(mean[:2], 2)} vs planned {plan_stops[wi]} (order/frame)")
            ok("stops")
            R["values"]["stop_poses_route"] = [list(map(float, s)) for s in stops]
            if kind == "occupied":
                hx, hy = start_from_route(room["positions_route"][trial["position"]], leg)
                span = (events[0]["t"], events[-1]["t"])
                counts = []
                for k in np.flatnonzero((ts >= span[0]) & (ts <= span[1])):
                    x, y, th = poses[k]
                    ang = th + np.radians(360.0 - np.asarray(L["angles"][k], float))
                    r = np.asarray(L["dists"][k], float) / 1000.0
                    g = (r > 0.1) & (r < 11.9)
                    counts.append(int((((x + r[g] * np.cos(ang[g])) - hx) ** 2 + ((y + r[g] * np.sin(ang[g])) - hy) ** 2 < 0.35 ** 2).sum()))
                counts = np.array(counts)
                R["values"]["visibility_audit"] = dict(criterion="fail if any scan of the mission span has >= 3 LiDAR returns within 0.35 m "
                                                                  "of the hidden mark (SLAM poses, start frame)",
                                                       scans_audited=int(len(counts)), scans_failing=int((counts >= 3).sum()),
                                                       note="audits every SAVED scan; device-side drops are bounded by the LiDAR timing check")
                if len(counts) == 0 or (counts >= 3).any():
                    fail("visibility", f"target visible in {(counts >= 3).sum()} scans")
                ok("visibility")
        except Exception as exc:
            fail("tracking", f"SLAM/audit error {exc!r}")
    else:
        fail("tracking", "not run (LiDAR failed)")
    out = None
    if all(R["checks"].values()) and len(W) == 3:
        leg = float(room["leg_m"])
        maps = causal_maps(poses, (L["angles"], L["dists"]), ts, wins, leg)
        out = dict(cfr=np.stack(W).astype(np.complex64), packets=np.array([c["packets"] for c in cov]),
                   stop_poses_route=np.array(R["values"]["stop_poses_route"], np.float32), maps=maps,
                   attempt=attempt, raw_sha256=json.dumps(hashes, sort_keys=True))
    return finish(study, room_id, R, processed, out)


def finish(study, room_id, R, processed, out):
    R["pass"] = bool(R["checks"]) and all(R["checks"].values()) and out is not None
    if processed.is_file():
        processed.unlink()                                       # never leave a stale processed file behind
    if R["pass"]:
        processed.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(processed, **out)
    qd = study / "qc" / room_id
    qd.mkdir(parents=True, exist_ok=True)
    (qd / f"{R['attempt']}.json").write_text(json.dumps(R, indent=1, default=str))
    with open(qd / "ledger.jsonl", "a") as f:
        f.write(json.dumps(dict(attempt=R["attempt"], trial=R.get("trial"), checked=R["checked"], pass_=R["pass"],
                                problems=R["problems"][:5])) + "\n")
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", required=True); ap.add_argument("--room", required=True); ap.add_argument("--attempt", required=True)
    a = ap.parse_args()
    r = qc(a.study, a.room, a.attempt)
    print(json.dumps(dict(attempt=r["attempt"], pass_=r["pass"], problems=r["problems"]), indent=1))


if __name__ == "__main__":
    main()

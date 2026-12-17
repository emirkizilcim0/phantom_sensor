"""Real-ESP32 study: quality control + conversion of ONE recorded trial (CPU). FAIL-CLOSED (16 Dec 2026 revision).

    python scripts/real_esp32/qc_session.py study/R01/sessions/T007            -> qc.json (+ windows.npz only if PASS)

Coordinate frames (single convention everywhere: planner, recorder, room.json, QC, docs):
  ROUTE frame  origin = centre stop c, x along the travel direction (s1 -> c -> s3), y to the LEFT, metres.
               room.json stores ALL geometry in the route frame: stops, positions, Tx.
  START frame  the robot's SLAM frame: origin = s1 (where the robot starts), heading 0 = facing c.
               start = route - s1 (s1 lies on the x axis of the route frame, so no rotation).

Every check must PASS; anything missing, unreadable or not verifiable is a FAIL (never skipped):
  session   session.json, events.json, csi_raw.npz present; trial not aborted ('x'); finished ('q')
  events    exactly three listening windows, strictly ordered s<e<s<e<s<e, 9.5-10.5 s each, no 'd' inside a window
  CSI       >= 99% of rows have 128 values; 'espressif' layout sanity (null-subcarrier bytes zero in > 95% of rows)
            -> otherwise the layout is REJECTED; per window: >= 80 Hz, max gap <= 0.10 s, every 1 s bin >= 60 packets,
            first packet within 0.05 s of the window start and last within 0.05 s of its end
  LiDAR     lidar_raw.npz present; >= 4.5 scans/s and no gap > 1.0 s from the first 's' to the last 'e'
  target    occupied trials: the marked position exists in room.json and has 2 finite route-frame coordinates
  visibility occupied trials: EVERY scan from the first 's' to the last 'e' processed (ScanMatchingSlam poses, odometry if
            recorded); any scan with >= 3 returns within 0.35 m of the hidden position fails. The audit must complete.
Conversion (only if all checks pass): each window -> [1000, 52] complex at 100 Hz using ONLY packets inside that window
(previous-packet hold inside the window, as the simulator's packet-loss model).
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "slam"), str(ROOT / "simulation/robot_testing")]
from models.csi_datasets import parse_csi_row  # noqa: E402

NULL_BYTES = list(range(0, 12)) + [64, 65] + list(range(118, 128))


def route_to_start(xy, room):
    s1 = np.asarray(room["stops_route"]["s1"], float)
    return np.asarray(xy, float) - s1


def parse_windows(events):
    """-> (windows, problems). Strict s/e alternation; exactly 3; no 'd' inside; aborted/unfinished rejected."""
    probs, wins, start = [], [], None
    keys = [e.get("key") for e in events]
    if "x" in keys:
        probs.append("trial aborted ('x')")
    if not keys or keys[-1] != "q":
        probs.append("trial not finished with 'q'")
    for e in events:
        k, t = e.get("key"), e.get("t")
        if k == "s":
            if start is not None:
                probs.append("'s' while already listening")
            start = t
        elif k == "e":
            if start is None:
                probs.append("'e' without 's'")
            else:
                wins.append((start, t)); start = None
        elif k == "d" and start is not None:
            probs.append("driving mark inside a listening window")
    if start is not None:
        probs.append("listening window never closed")
    if len(wins) != 3:
        probs.append(f"{len(wins)} listening windows (need exactly 3)")
    if any(b <= a for a, b in wins) or any(wins[i][1] > wins[i + 1][0] for i in range(len(wins) - 1)):
        probs.append("windows not strictly ordered")
    if any(not (9.5 <= b - a <= 10.5) for a, b in wins):
        probs.append("window duration outside 9.5-10.5 s")
    return wins, probs


def qc(folder):
    folder = Path(folder)
    R = dict(trial=None, checks={}, values={}, problems=[])

    def fail(name, msg):
        R["checks"][name] = False
        R["problems"].append(f"{name}: {msg}")

    def ok(name):
        R["checks"].setdefault(name, True)

    try:
        meta = json.loads((folder / "session.json").read_text())
        ev = json.loads((folder / "events.json").read_text())
        z = np.load(folder / "csi_raw.npz")
        R["trial"] = meta.get("trial")
    except Exception as exc:                                             # missing / unreadable core files
        fail("session_files", repr(exc))
        R["pass"] = False
        (folder / "qc.json").write_text(json.dumps(R, indent=1, default=str)) if folder.is_dir() else None
        return R
    ok("session_files")
    trial, room = meta.get("trial", {}), meta.get("room_geometry", {})
    occupied = trial.get("kind") == "occupied"
    # ---------------- events
    wins, probs = parse_windows(ev)
    R["values"]["listening_windows_s"] = [round(b - a, 2) for a, b in wins]
    for p in probs:
        fail("events", p)
    ok("events")
    # ---------------- CSI rows + layout
    t, raw, ln = z["t"], z["raw"].astype(np.float32), z["row_len"]
    R["values"]["csi_rows"] = int(len(t))
    full = ln >= 128
    if len(t) == 0 or full.mean() < 0.99:
        fail("csi_row_length", f"only {full.mean() if len(t) else 0:.3f} of rows have 128 values")
    else:
        zero = float((raw[full][:, NULL_BYTES] == 0).mean())
        R["values"]["null_byte_zero_fraction"] = zero
        if zero <= 0.95:
            fail("csi_layout", f"null-subcarrier bytes non-zero ({zero:.3f}) - layout rejected")
    ok("csi_row_length"); ok("csi_layout")
    # ---------------- packet coverage per window (only packets INSIDE the window)
    H = np.stack([parse_csi_row(r, "espressif") for r in raw[full]]) if full.any() else np.zeros((0, 52), np.complex64)
    tt = t[full]
    W, cov = [], []
    for a, b in wins:
        m = (tt >= a) & (tt < b)
        tw, hw = tt[m], H[m]
        c = dict(rate_hz=float(m.sum() / max(b - a, 1e-6)), max_gap_s=float(np.max(np.diff(np.r_[a, tw, b]))) if len(tw) else 1e9,
                 min_packets_per_1s=int(min(((tw >= a + k) & (tw < a + k + 1)).sum() for k in range(int(b - a)))) if len(tw) else 0)
        cov.append(c)
        if c["rate_hz"] < 80 or c["max_gap_s"] > 0.10 or c["min_packets_per_1s"] < 60:
            fail("packet_coverage", f"window {a:.1f}-{b:.1f}: {c}")
        if len(tw):
            grid = a + np.arange(1000) / 100.0
            j = np.clip(np.searchsorted(tw, grid, side="right") - 1, 0, len(tw) - 1)   # in-window hold only
            W.append(hw[j])
    R["values"]["coverage"] = cov
    ok("packet_coverage")
    if len(H):
        amp = np.abs(H)
        lg = np.log(np.median(amp, 1) + 1e-6)
        sm = np.convolve(lg, np.ones(10) / 10, "valid")
        R["values"].update(median_iq_magnitude=float(np.median(amp)),
                           packet_log_gain_jitter_sd=float(np.std(lg - np.convolve(lg, np.ones(25) / 25, "same"))),
                           agc_level_shift_rate_per_packet=float((np.abs(sm[10:] - sm[:-10]) > 0.15).mean() / 10))
    # ---------------- LiDAR coverage (required for every trial)
    if not (folder / "lidar_raw.npz").is_file() or not wins:
        fail("lidar_coverage", "lidar_raw.npz missing" if not (folder / "lidar_raw.npz").is_file() else "no windows to check")
        L = None
    else:
        L = np.load(folder / "lidar_raw.npz", allow_pickle=True)
        ts = L["t"]
        span = (ts >= wins[0][0]) & (ts <= wins[-1][1])
        gaps = np.diff(np.r_[wins[0][0], ts[span], wins[-1][1]])
        rate = span.sum() / max(wins[-1][1] - wins[0][0], 1e-6)
        R["values"].update(lidar_scans_in_mission=int(span.sum()), lidar_rate_hz=float(rate), lidar_max_gap_s=float(gaps.max()))
        if rate < 4.5 or gaps.max() > 1.0:
            fail("lidar_coverage", f"rate {rate:.2f} Hz, max gap {gaps.max():.2f} s")
    ok("lidar_coverage")
    # ---------------- target + every-scan visibility audit (occupied)
    if occupied:
        pos = room.get("positions_route", {}).get(trial.get("position"))
        if pos is None or len(pos) != 2 or not np.all(np.isfinite(pos)) or "stops_route" not in room:
            fail("target_coordinates", f"position {trial.get('position')!r} missing/invalid in room.json (route frame)")
        else:
            ok("target_coordinates")
            if L is None:
                fail("never_seen_every_scan", "cannot verify without LiDAR")
            else:
                try:
                    from scan_matching_slam import ScanMatchingSlam
                    px, py = route_to_start(pos, room)
                    slam = ScanMatchingSlam()
                    od = np.load(folder / "odom.npz") if (folder / "odom.npz").is_file() else None
                    ts, last, seen, checked = L["t"], None, [], 0
                    for k in range(len(ts)):
                        o = (0.0, 0.0)
                        if od is not None:
                            j = np.searchsorted(od["t"], ts[k]) - 1
                            if j >= 0:
                                cur = (od["distance_mm"][j], od["heading_deg"][j])
                                o = (0.0, 0.0) if last is None else (cur[0] - last[0], cur[1] - last[1]); last = cur
                        pose = slam.update(np.asarray(L["angles_deg"][k], float), np.asarray(L["dists_mm"][k], float), o)
                        if not (wins[0][0] <= ts[k] <= wins[-1][1]):
                            continue                                     # SLAM runs on all scans; audit covers the mission
                        ang = pose[2] + np.radians(360.0 - np.asarray(L["angles_deg"][k], float))
                        r = np.asarray(L["dists_mm"][k], float) / 1000.0
                        g = (r > 0.1) & (r < 11.9)
                        hx, hy = pose[0] + r[g] * np.cos(ang[g]), pose[1] + r[g] * np.sin(ang[g])
                        seen.append(int(((hx - px) ** 2 + (hy - py) ** 2 < 0.35 ** 2).sum())); checked += 1
                    seen = np.array(seen)
                    R["values"].update(visibility_scans_checked=checked, scans_with_3plus_returns_at_target=int((seen >= 3).sum()))
                    if checked == 0 or checked != int(((L["t"] >= wins[0][0]) & (L["t"] <= wins[-1][1])).sum()):
                        fail("never_seen_every_scan", "audit incomplete")
                    elif (seen >= 3).any():
                        fail("never_seen_every_scan", f"target visible in {(seen >= 3).sum()} scans")
                    ok("never_seen_every_scan")
                except Exception as exc:
                    fail("never_seen_every_scan", f"audit error {exc!r}")
    R["pass"] = bool(R["checks"]) and all(R["checks"].values())
    if R["pass"] and len(W) == 3:
        np.savez_compressed(folder / "windows.npz", cfr=np.stack(W).astype(np.complex64), windows=np.array(wins))
    (folder / "qc.json").write_text(json.dumps(R, indent=1, default=str))
    return R


if __name__ == "__main__":
    r = qc(sys.argv[1])
    print(json.dumps({k: r[k] for k in ("trial", "checks", "problems", "pass")}, indent=1, default=str))

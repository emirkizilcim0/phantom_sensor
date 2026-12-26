"""The multi-person system on the real robot: live run, recording and replay (7 Dec 2026).

Hardware: an RPLIDAR on the robot (USB serial), an ESP32 receiver on the robot streaming CSI over USB serial
(lines with a bracketed list of integers, as in models/human_presence.SerialCsiSource), optionally the robot's
wheel odometry over serial, and one ESP32 transmitter somewhere in the building.

Setup inputs (zero prior, as in the simulator): only where the transmitter is, measured from the robot's start
pose: ``--tx X Y`` in metres, X straight ahead of the robot, Y to its left. The map, the robot's path and the
people are all found by the system itself.

    python slam/robot_live.py live --lidar COM3 --csi COM4 --tx 4.0 1.5                  # run it
    python slam/robot_live.py live --lidar COM3 --csi COM4 --tx 4.0 1.5 --record sessions/day1_empty
    python slam/robot_live.py replay sessions/day1_empty                                # run a recording again
    python slam/robot_live.py export-sim datasets/robot_rx/area5_test_s31.npz sessions/sim_check
    python slam/robot_live.py replay sessions/sim_check                                 # end-to-end pipeline check
    python slam/robot_live.py check sessions/day1_empty                                 # rates and formats of a recording

Per LiDAR scan (same order as the simulator, slam/robot_rx_interactive.py): the scan cleaner network removes
fake returns -> scan-matching SLAM on the cleaned scan (+ wheel odometry when there is any) -> the networks
(slam/person_fusion_mp.MultiPersonFusion). Wi-Fi: when the robot has stood still for 0.4 s the CSI stream is
used; every 0.25 s the latest 4 s are resampled to 100 Hz (the rate the Wi-Fi network was trained at) and
passed to the Wi-Fi network; driving stops it.

Odometry protocol (optional, --odom PORT): the robot's microcontroller prints lines "ODOM <distance_mm>
<heading_deg>" with the TOTAL distance driven (forward positive) and the TOTAL heading change (counter-
clockwise positive) since power-on. Without odometry the SLAM uses the scans alone (slower driving helps).

A session folder holds lidar.npz (t, angles_deg [N,360], dists_mm [N,360]), csi.npz (t, amp [M,52]),
odom.npz (t, distance_mm, heading_deg) and session.json (tx, ports, start time); results.npz is written by
replay. ASSUMPTION: the ESP32 firmware reports the same 52 subcarriers in the same order as the 3DO / HALOC
recordings; check this with the first recording (see docs/REAL_HARDWARE_PLAN.md).
"""
from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "slam", ROOT / "models"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

FS = 100.0                # Hz: CSI rate the Wi-Fi network expects
HISTORY, HOP = 400, 25    # 4 s window, a decision every 0.25 s
STILL_S = 0.4             # standing this long starts Wi-Fi sensing
BEAMS = 360


def regularise(angles_deg, dists_mm):
    """Any RPLIDAR scan -> 360 beams (clockwise degrees 0..359, mm, 0 = no return), the format of the system."""
    a = np.asarray(angles_deg, float).ravel()
    d = np.asarray(dists_mm, float).ravel()
    out = np.zeros(BEAMS, np.float32)
    ok = np.isfinite(a) & np.isfinite(d) & (d > 0)
    idx = np.rint(a[ok]).astype(int) % BEAMS
    best = np.full(BEAMS, np.inf)
    np.minimum.at(best, idx, d[ok])
    out[np.isfinite(best)] = best[np.isfinite(best)]
    return np.arange(BEAMS, dtype=np.float32), out


# --------------------------------------------------------------------------- the pipeline
class Pipeline:
    """Cleaner -> SLAM -> networks, plus Wi-Fi start / stop and resampling. Not thread safe: call from one thread."""

    def __init__(self, checkpoints, tx_xy, odometry=True):
        import torch
        from person_fusion_mp import MultiPersonFusion
        from scan_matching_slam import ScanMatchingSlam
        torch.set_num_threads(2)                     # leave the other cores to the serial readers and the view
        self.slam = ScanMatchingSlam(size_m=40.0)    # +-20 m around the start (as in the builds: same poses, faster)
        self.fusion = MultiPersonFusion(Path(checkpoints), (0.0, 0.0), np.asarray(tx_xy, float))
        self.odometry = odometry
        self.odo_heading = 0.0
        self.last_t = None
        self.last_pose = np.zeros(3)
        self.still_since = None
        self.streaming = False
        self.csi_t, self.csi_amp = [], []
        self.next_decision = None
        self.wifi_score = None
        self.report = None

    # ---- Wi-Fi
    def on_csi(self, t, amp52):
        if not self.streaming:
            return
        self.csi_t.append(float(t))
        self.csi_amp.append(np.asarray(amp52, np.float32))
        while self.next_decision is not None and t >= self.next_decision:
            ts = np.asarray(self.csi_t)
            if ts[0] > self.next_decision - HISTORY / FS + 0.05:      # not 4 s of data yet
                self.next_decision += HOP / FS
                continue
            grid = self.next_decision - HISTORY / FS + np.arange(HISTORY) / FS
            amp = np.stack(self.csi_amp)
            window = np.stack([np.interp(grid, ts, amp[:, k]) for k in range(amp.shape[1])], 1).astype(np.float32)
            self.wifi_score = float(self.fusion.csi_window(self.next_decision, window))
            self.next_decision += HOP / FS
            keep = ts > self.next_decision - HISTORY / FS - 1.0        # memory: the last ~5 s of packets
            self.csi_t = list(ts[keep])
            self.csi_amp = [a for a, k in zip(self.csi_amp, keep) if k]

    def _start_wifi(self, t, robot):
        self.streaming = True
        self.csi_t, self.csi_amp = [], []
        self.next_decision = t + HISTORY / FS
        self.fusion.csi_start(robot)

    def _stop_wifi(self):
        if self.streaming:
            self.fusion.csi_stop()
        self.streaming = False
        self.wifi_score = None

    # ---- LiDAR
    def on_scan(self, t, angles_deg, dists_mm, odom=(0.0, 0.0)):
        """``odom`` = (forward mm, counter-clockwise degrees) since the previous scan."""
        dt = 0.18 if self.last_t is None else max(1e-3, t - self.last_t)
        self.last_t = t
        a, d = regularise(angles_deg, dists_mm)
        self.odo_heading += np.radians(odom[1])
        ca, cd = self.fusion.clean(a, d, self.odo_heading)
        pose = self.slam.update(ca, cd, odom)
        robot, heading = pose[:2].copy(), float(pose[2])
        if self.odometry:
            moving = abs(odom[0]) > 4.0 or abs(odom[1]) > 0.3
        else:                                                         # no wheels: SLAM motion
            step = np.linalg.norm(pose[:2] - self.last_pose[:2])
            turn = abs((pose[2] - self.last_pose[2] + np.pi) % (2 * np.pi) - np.pi)
            moving = step > 0.02 or turn > np.radians(1.0)
        self.last_pose = pose.copy()
        if moving:
            self.still_since = None
            self._stop_wifi()
        else:
            self.still_since = t if self.still_since is None else self.still_since
            if not self.streaming and t - self.still_since >= STILL_S:
                self._start_wifi(t, robot)
        self.fusion.scan(t, dt, ca, cd, robot, heading, moving)
        self.report = self.fusion.report(t, robot)
        self.report.update(t=t, robot=robot, heading=heading, moving=moving, wifi=self.wifi_score,
                           streaming=self.streaming)
        return self.report


def describe(rep):
    ppl = rep["people"]
    v = sum(p["status"] == "LoS" for p in ppl)
    who = ", ".join(f"human {p['status']} {p['dist']:.1f} m" for p in ppl[:4])
    wifi = "driving" if rep["moving"] else ("Wi-Fi " + ("warming up" if rep["wifi"] is None else f"P={rep['wifi']:.2f}"))
    return (f"t={rep['t']:7.1f}s robot ({rep['robot'][0]:5.1f},{rep['robot'][1]:5.1f}) {wifi:16s} "
            f"{len(ppl)} people ({v} visible, {len(ppl) - v} hidden) {who}  [cleaner removed {rep['scan_removed']:.0%}]")


# --------------------------------------------------------------------------- recording
class Recorder:
    def __init__(self, folder, meta):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / "session.json").write_text(json.dumps(meta, indent=1) + "\n")
        self.lidar, self.csi, self.odom = [], [], []
        self.last_save = time.time()

    def save(self):
        if self.lidar:
            t, a, d = zip(*self.lidar)
            np.savez(self.folder / "lidar.npz", t=np.array(t), angles_deg=np.stack(a), dists_mm=np.stack(d))
        if self.csi:
            t, amp = zip(*self.csi)
            np.savez(self.folder / "csi.npz", t=np.array(t), amp=np.stack(amp))
        if self.odom:
            np.savez(self.folder / "odom.npz", **dict(zip(("t", "distance_mm", "heading_deg"), np.array(self.odom).T)))
        self.last_save = time.time()


class OdomSerialSource:
    """Lines "ODOM <total distance mm> <total heading deg>" from the robot's microcontroller."""

    def __init__(self, port, baud=115200):
        self.port, self.baud, self.latest = port, baud, None
        self._stop = threading.Event()

    def start(self, on_odom):
        def run():
            import serial
            with serial.Serial(self.port, self.baud, timeout=1) as ser:
                while not self._stop.is_set():
                    parts = ser.readline().decode(errors="ignore").split()
                    if len(parts) == 3 and parts[0] == "ODOM":
                        try:
                            on_odom(time.time(), float(parts[1]), float(parts[2]))
                        except ValueError:
                            pass
        threading.Thread(target=run, daemon=True).start()

    def stop(self):
        self._stop.set()


def live(args):
    from models.human_presence import SerialCsiSource
    from lidar_slam import RPLidarScanSource
    pipe = Pipeline(args.checkpoints, args.tx, odometry=args.odom is not None)
    rec = Recorder(args.record, dict(tx=list(args.tx), lidar=args.lidar, csi=args.csi, odom=args.odom,
                                     started=time.strftime("%Y-%m-%d %H:%M:%S"), checkpoints=str(args.checkpoints))) \
        if args.record else None
    csi_q, odom_state = queue.Queue(), dict(now=None, last=None)
    lidar = RPLidarScanSource(args.lidar)
    lidar.start()
    # parse the ESP32 bytes the way the installed Wi-Fi network's measured training data was parsed
    csi = SerialCsiSource(args.csi, args.csi_baud, layout=pipe.fusion.csi_net.layout) if args.csi else None
    if csi:
        csi.start(lambda amp, _truth, t: csi_q.put((t, amp)))
    odo = OdomSerialSource(args.odom) if args.odom else None
    if odo:
        def on_odom(t, dist, head):
            odom_state["now"] = (dist, head)
            if rec:
                rec.odom.append((t, dist, head))
        odo.start(on_odom)
    view = View() if args.view else None
    print("Running. Ctrl+C to stop." + (f" Recording to {args.record}." if rec else ""), flush=True)
    last_print = 0.0
    try:
        while True:
            while not csi_q.empty():
                t, amp = csi_q.get()
                pipe.on_csi(t, amp)
                if rec:
                    rec.csi.append((t, np.asarray(amp, np.float32)))
            scan = lidar.get(timeout=1.0)
            if scan is None:
                continue
            odom = (0.0, 0.0)
            if odom_state["now"] is not None:
                if odom_state["last"] is not None:
                    odom = (odom_state["now"][0] - odom_state["last"][0], odom_state["now"][1] - odom_state["last"][1])
                odom_state["last"] = odom_state["now"]
            a, d = regularise(scan.angles_deg, scan.dists_mm)
            if rec:
                rec.lidar.append((scan.t, a, d))
                if time.time() - rec.last_save > 30:
                    rec.save()
            rep = pipe.on_scan(scan.t, a, d, odom)
            if view and not view.draw(pipe, rep):
                break
            if time.time() - last_print > 1.0:
                print(describe(rep), flush=True)
                last_print = time.time()
    except KeyboardInterrupt:
        pass
    finally:
        lidar.stop()
        if csi:
            csi.stop()
        if odo:
            odo.stop()
        if rec:
            rec.save()
            print(f"saved {args.record}", flush=True)


# --------------------------------------------------------------------------- replay and the simulated check
def replay(args):
    folder = Path(args.session)
    meta = json.loads((folder / "session.json").read_text())
    with np.load(folder / "lidar.npz") as z:
        lt, la, ld = z["t"], z["angles_deg"], z["dists_mm"]
    ct, camp = (np.zeros(0), np.zeros((0, 52), np.float32))
    if (folder / "csi.npz").is_file():
        with np.load(folder / "csi.npz") as z:
            ct, camp = z["t"], z["amp"]
    have_odom = (folder / "odom.npz").is_file()
    if have_odom:
        with np.load(folder / "odom.npz") as z:
            ot, odist, ohead = z["t"], z["distance_mm"], z["heading_deg"]
    pipe = Pipeline(args.checkpoints, meta["tx"], odometry=have_odom)
    truth = None
    if (folder / "truth.npz").is_file():                       # simulated sessions only
        with np.load(folder / "truth.npz") as z:
            truth = dict(xy=z["xy"], present=z["present"], robot=z["robot"])
    rows, ci, t0 = [], 0, time.time()
    prev = None
    for i in range(len(lt)):
        while ci < len(ct) and ct[ci] <= lt[i]:
            pipe.on_csi(ct[ci], camp[ci])
            ci += 1
        odom = (0.0, 0.0)
        if have_odom:
            k = max(0, np.searchsorted(ot, lt[i], side="right") - 1)
            now = (odist[k], ohead[k])
            odom = (0.0, 0.0) if prev is None else (now[0] - prev[0], now[1] - prev[1])
            prev = now
        rep = pipe.on_scan(lt[i], la[i], ld[i], odom)
        rows.append(rep)
        if i % 200 == 0:
            print(describe(rep), flush=True)
    n_people = np.array([len(r["people"]) for r in rows])
    xy = np.full((len(rows), 4, 2), np.nan, np.float32)
    for i, r in enumerate(rows):
        for j, p in enumerate(r["people"][:4]):
            xy[i, j] = p["xy"]
    np.savez(folder / "results.npz", t=lt, count=n_people, people_xy=xy, robot=np.stack([r["robot"] for r in rows]),
             wifi=np.array([np.nan if r["wifi"] is None else r["wifi"] for r in rows]))
    ms = (time.time() - t0) / max(1, len(rows)) * 1000
    print(f"replayed {len(rows)} scans, {len(ct)} CSI packets: {ms:.0f} ms per scan "
          f"(a scan arrives every ~182 ms); people reported in {np.mean(n_people > 0):.0%} of scans", flush=True)
    if truth is not None:
        here = truth["present"]
        found = np.array([any(np.linalg.norm(np.asarray(p["xy"]) - truth["xy"][i]) < 1.0 for p in r["people"])
                          for i, r in enumerate(rows)])
        rob = np.stack([r["robot"] for r in rows])
        err = np.linalg.norm(rob - truth["robot"], axis=1)
        print(f"check against the simulation truth: person present in {here.mean():.0%} of scans; "
              f"reported within 1 m in {found[here].mean():.0%} of those; false reports when nobody is there "
              f"{np.mean(n_people[~here] > 0) if (~here).any() else float('nan'):.0%}; SLAM error median "
              f"{np.median(err):.2f} m", flush=True)


def check(args):
    """Is a recording what the system expects? Rates, gaps and value ranges of every stream."""
    folder = Path(args.session)
    ok = True
    with np.load(folder / "lidar.npz") as z:
        t, d = z["t"], z["dists_mm"]
    dt = np.diff(t)
    ret = (d > 0).mean(1)
    print(f"LiDAR: {len(t)} scans over {t[-1] - t[0]:.0f} s = {1 / np.median(dt):.1f} Hz (system: 5.5 Hz); "
          f"longest gap {dt.max():.2f} s; beams with a return {ret.mean():.0%} (median range "
          f"{np.median(d[d > 0]) / 1000:.1f} m)")
    if not 4.0 <= 1 / np.median(dt) <= 10.0:
        ok = False
        print("  ! scan rate far from 5.5 Hz: the detector's memory and SLAM expect about 5-10 scans per second")
    if (folder / "csi.npz").is_file():
        with np.load(folder / "csi.npz") as z:
            ct, amp = z["t"], z["amp"]
        cdt = np.diff(ct)
        rate = 1 / np.median(cdt) if len(cdt) else 0.0
        print(f"Wi-Fi: {len(ct)} packets, {amp.shape[1]} subcarriers, {rate:.0f} Hz (system: 100 Hz, resampled anyway); "
              f"gaps > 0.1 s: {int((cdt > 0.1).sum())}; amplitude median {np.median(amp):.3g}, "
              f"zero subcarriers {int((amp.max(0) == 0).sum())}")
        if amp.shape[1] != 52:
            ok = False
            print("  ! not 52 subcarriers: the firmware output differs from the 3DO / HALOC format")
        if rate < 50:
            ok = False
            print("  ! fewer than 50 packets per second: raise the ESP32 packet rate (the network looks at 0.3-12 Hz motion)")
    else:
        print("Wi-Fi: no csi.npz (LiDAR only)")
    if (folder / "odom.npz").is_file():
        with np.load(folder / "odom.npz") as z:
            print(f"odometry: {len(z['t'])} readings, {z['distance_mm'][-1] - z['distance_mm'][0]:.0f} mm driven, "
                  f"{z['heading_deg'][-1] - z['heading_deg'][0]:.0f} deg turned")
    else:
        print("odometry: none (SLAM uses the scans alone)")
    print("OK" if ok else "CHECK THE WARNINGS ABOVE")


def export_sim(args):
    """A simulated mission as a recorded session (RPLIDAR format, CSI only while standing at the stops,
    cumulative odometry), with the truth in truth.npz: checks the live pipeline end to end without hardware."""
    z = np.load(args.mission)
    pose, times, odom = z["patrol_pose"], z["patrol_times"], z["patrol_odom"]
    start = pose[0]
    c, s = np.cos(start[2]), np.sin(start[2])
    to_start = lambda xy: (np.atleast_2d(xy)[:, :2] - start[:2]) @ np.array([[c, -s], [s, c]])
    out = Path(args.session)
    out.mkdir(parents=True, exist_ok=True)
    angles, dists = z["patrol_angles"], z["patrol_dists"]
    np.savez(out / "lidar.npz", t=times, angles_deg=angles, dists_mm=dists)
    fs = float(z["fs"])
    ct, camp = [], []
    for k, row in enumerate(z["stops_patrol"]):
        t_a, t_b = row[:2]
        n = int(min(z["sense_len"][k], (t_b - t_a) * fs))
        ct.append(t_a + np.arange(n) / fs)
        camp.append(z["sense_csi"][k][:n])
    np.savez(out / "csi.npz", t=np.concatenate(ct), amp=np.concatenate(camp).astype(np.float32))
    np.savez(out / "odom.npz", t=times, distance_mm=np.cumsum(odom[:, 0]), heading_deg=np.cumsum(odom[:, 1]))
    if "patrol_people_xy" in z.files:
        hx, hp = z["patrol_people_xy"][:, 0], z["patrol_people_present"][:, 0]
    else:
        hx, hp = z["patrol_human_xy"], z["patrol_human_present"]
    np.savez(out / "truth.npz", xy=to_start(hx), present=hp.astype(bool), robot=to_start(pose[:, :2]))
    tx = to_start(z["tx"][:2])[0]
    (out / "session.json").write_text(json.dumps(dict(tx=[float(tx[0]), float(tx[1])], source=str(args.mission),
                                                      note="simulated mission exported as a session"), indent=1) + "\n")
    print(f"exported {args.mission} -> {out}: {len(times)} scans, {sum(map(len, ct))} CSI packets, "
          f"Tx at ({tx[0]:.2f}, {tx[1]:.2f}) m from the start pose", flush=True)


# --------------------------------------------------------------------------- a small live view
class View:
    """Robot-centred map (SLAM), the cleaned scan and the reported people. Esc closes it."""

    def __init__(self, size=700, span=16.0):
        import pygame
        self.pg, self.size, self.span = pygame, size, span
        pygame.init()
        self.screen = pygame.display.set_mode((size, size + 60))
        pygame.display.set_caption("Phantom Sensor - live")
        self.font = pygame.font.SysFont("consolas", 15)

    def px(self, xy, robot):
        s = self.size / self.span
        rel = np.atleast_2d(xy) - robot
        return np.column_stack([self.size / 2 + rel[:, 0] * s, self.size / 2 - rel[:, 1] * s]).astype(int)

    def draw(self, pipe, rep):
        pg = self.pg
        for e in pg.event.get():
            if e.type == pg.QUIT or (e.type == pg.KEYDOWN and e.key == pg.K_ESCAPE):
                return False
        self.screen.fill((245, 246, 248))
        robot = rep["robot"]
        occ = np.argwhere(pipe.slam.logodds > 1.0)
        if len(occ):
            xy = np.column_stack([occ[:, 1], occ[:, 0]]) * pipe.slam.res - pipe.slam.offset
            for x, y in self.px(xy, robot)[::2]:
                if 0 <= x < self.size and 0 <= y < self.size:
                    self.screen.set_at((x, y), (40, 40, 40))
        rx, ry = self.px(robot, robot)[0]
        pg.draw.circle(self.screen, (37, 99, 235), (rx, ry), 7)
        tx = self.px(pipe.fusion.tx, robot)[0]
        pg.draw.polygon(self.screen, (160, 40, 160), [(tx[0], tx[1] - 8), (tx[0] - 7, tx[1] + 6), (tx[0] + 7, tx[1] + 6)])
        for p in rep["people"]:
            x, y = self.px(p["xy"], robot)[0]
            col = (30, 150, 70) if p["status"] == "LoS" else (210, 50, 40)
            pg.draw.circle(self.screen, col, (x, y), 9, 3)
            self.screen.blit(self.font.render(f"Human {p['status']}", True, col), (x + 10, y - 8))
        self.screen.blit(self.font.render(describe(rep)[:95], True, (20, 20, 20)), (8, self.size + 8))
        self.screen.blit(self.font.render("blue = robot, purple = Wi-Fi transmitter, green = visible, red = hidden; Esc quits",
                                          True, (90, 90, 90)), (8, self.size + 32))
        pg.display.flip()
        return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    lv = sub.add_parser("live", help="run on the robot")
    lv.add_argument("--lidar", required=True, help="RPLIDAR serial port, e.g. COM3 or /dev/ttyUSB0")
    lv.add_argument("--csi", help="ESP32 receiver serial port (without it: LiDAR only)")
    lv.add_argument("--csi-baud", type=int, default=921600)
    lv.add_argument("--odom", help="wheel odometry serial port (lines 'ODOM <total mm> <total deg>')")
    lv.add_argument("--tx", type=float, nargs=2, required=True, help="transmitter X (ahead) Y (left) from the start, m")
    lv.add_argument("--record", help="also save the raw streams to this session folder")
    lv.add_argument("--view", action="store_true", help="show a live map window")
    rp = sub.add_parser("replay", help="run a recorded session again")
    rp.add_argument("session")
    ex = sub.add_parser("export-sim", help="a simulated mission as a session folder (pipeline check)")
    ex.add_argument("mission")
    ex.add_argument("session")
    ck = sub.add_parser("check", help="rates and formats of a recorded session")
    ck.add_argument("session")
    for p in (lv, rp):
        p.add_argument("--checkpoints", type=Path, default=ROOT / "slam_out")
    args = ap.parse_args()
    {"live": live, "replay": replay, "export-sim": export_sim, "check": check}[args.cmd](args)


if __name__ == "__main__":
    main()

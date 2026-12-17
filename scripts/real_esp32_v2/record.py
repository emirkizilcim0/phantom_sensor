"""Pilot v2 recorder for ONE attempt of ONE planned trial (study-only; the deployed readers are unchanged).

    python -m scripts.real_esp32_v2.record --study D:/kiroshi_study_v2 --room R01 --trial T007 --operator OP1 --participant S01 \
        --heading-deg 180 --posture seated --lidar COM3 --csi COM4 [--odom COM5]

* Planned trial id (from plan.json) is separate from the immutable ATTEMPT id  <trial>__a<NN>__<YYYYmmddTHHMMSS>.
  Every attempt gets a new folder (exclusive create); nothing is ever overwritten; retries are grouped by trial later.
* Raw ESP32 serial lines are kept VERBATIM with host timestamps (gzip). Parsing happens offline in qc.py.
* LiDAR: a study-only reader keeps EVERY scan the driver delivers (unbounded list, own sequence counter) and logs every
  driver error / reconnect with time. Device-side drops cannot be counted directly; qc.py infers them from scan timing.
* Keys (type, Enter):  b begin mission (robot at s1)  s start listening  e end listening  d driving  t turning
                       x abort (attempt kept, QC fails)  q finish and save
"""
from __future__ import annotations

import argparse, gzip, json, sys, threading, time
from pathlib import Path
import numpy as np

from .common import PROTOCOL_VERSION, read_json, sha256_file

ROOT = Path(__file__).resolve().parents[2]


class AttemptWriter:
    """Collects one attempt and writes it atomically into a NEW folder. Used by the hardware recorder AND the rehearsal."""

    def __init__(self, study, room, trial_id, meta):
        self.study, self.room = Path(study), room
        plan = read_json(self.study / "rooms" / room / "plan.json")
        trial = next((t for t in plan["trials"] if t["trial"] == trial_id), None)
        if trial is None:
            raise SystemExit(f"{trial_id} is not a planned trial of {room} (use the PLANNED id; attempts are numbered automatically)")
        base = self.study / "raw" / room
        base.mkdir(parents=True, exist_ok=True)
        n = len(list(base.glob(f"{trial_id}__a*"))) + 1
        self.attempt = f"{trial_id}__a{n:02d}__{time.strftime('%Y%m%dT%H%M%S')}"
        self.folder = base / self.attempt
        self.folder.mkdir(exist_ok=False)
        self.meta = dict(protocol=PROTOCOL_VERSION, room=room, trial=trial, attempt=self.attempt, attempt_number=n,
                         plan_sha256=plan["plan_sha256"], started=time.strftime("%Y-%m-%d %H:%M:%S"), host_clock="time.time() seconds",
                         **meta)
        self.csi, self.scans, self.odom, self.events, self.lidar_log = [], [], [], [], []
        self.lock = threading.Lock()

    def add_csi_line(self, t, line):
        with self.lock:
            self.csi.append((t, line.rstrip("\r\n")))

    def add_scan(self, t, angles, dists, quality=None):
        with self.lock:
            self.scans.append((len(self.scans), t, np.asarray(angles, np.float32), np.asarray(dists, np.float32),
                               None if quality is None else np.asarray(quality, np.float32)))

    def add_odom(self, t, dist_mm, head_deg):
        with self.lock:
            self.odom.append((t, dist_mm, head_deg))

    def add_event(self, t, key):
        with self.lock:
            self.events.append(dict(t=t, key=key))

    def add_lidar_log(self, t, kind, msg=""):
        with self.lock:
            self.lidar_log.append(dict(t=t, kind=kind, msg=str(msg)[:300]))

    def finish(self):
        with self.lock:
            f = self.folder
            with gzip.open(f / "csi_raw.txt.gz", "wt", encoding="utf-8") as g:
                for t, line in self.csi:
                    g.write(f"{t:.6f}\t{line}\n")
            np.savez_compressed(f / "lidar_scans.npz", seq=np.array([s[0] for s in self.scans], np.int64),
                                t=np.array([s[1] for s in self.scans], np.float64),
                                angles=np.array([s[2] for s in self.scans], dtype=object), dists=np.array([s[3] for s in self.scans], dtype=object),
                                n_meas=np.array([len(s[2]) for s in self.scans], np.int32))
            if self.odom:
                np.savez(f / "odom.npz", **dict(zip(("t", "distance_mm", "heading_deg"), np.array(self.odom).T)))
            (f / "events.json").write_text(json.dumps(self.events, indent=1))
            (f / "lidar_log.json").write_text(json.dumps(self.lidar_log, indent=1))
            self.meta.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), csi_lines=len(self.csi), lidar_scans=len(self.scans),
                             odom_samples=len(self.odom), events=len(self.events))
            (f / "session.json").write_text(json.dumps(self.meta, indent=1))
            hashes = {p.name: sha256_file(p) for p in sorted(f.iterdir()) if p.is_file()}
            (f / "RAW_SHA256.json").write_text(json.dumps(hashes, indent=1))
        return f


# ------------------------------------------------------------------------------------------------ hardware readers
def csi_reader(port, baud, w, stop):
    import serial
    with serial.Serial(port, baud, timeout=1) as ser:
        while not stop.is_set():
            line = ser.readline()
            if line:
                w.add_csi_line(time.time(), line.decode(errors="replace"))


def lidar_reader(port, w, stop):
    """Study-only RPLIDAR reader: every delivered scan is stored; errors and reconnects are logged (never silent)."""
    from rplidar import RPLidar
    while not stop.is_set():
        lidar = None
        try:
            lidar = RPLidar(port, baudrate=115200, timeout=3)
            w.add_lidar_log(time.time(), "connect", lidar.get_health())
            for k, raw in enumerate(lidar.iter_scans(max_buf_meas=5000)):
                if stop.is_set():
                    break
                if k == 0:
                    w.add_lidar_log(time.time(), "first_scan_discarded"); continue
                arr = np.asarray(raw, np.float32)                  # (quality, angle_deg, distance_mm)
                w.add_scan(time.time(), arr[:, 1], arr[:, 2], arr[:, 0])
        except Exception as exc:
            w.add_lidar_log(time.time(), "error_reconnect", repr(exc))
            time.sleep(0.2)
        finally:
            if lidar is not None:
                for fn in ("stop", "stop_motor", "disconnect"):
                    try:
                        getattr(lidar, fn)()
                    except Exception:
                        pass


def odom_reader(port, w, stop):
    import serial
    with serial.Serial(port, 115200, timeout=1) as ser:
        while not stop.is_set():
            p = ser.readline().decode(errors="ignore").split()
            if len(p) == 3 and p[0] == "ODOM":
                try:
                    w.add_odom(time.time(), float(p[1]), float(p[2]))
                except ValueError:
                    pass


def main():
    ap = argparse.ArgumentParser()
    for k in ("--study", "--room", "--trial", "--operator", "--participant", "--lidar", "--csi"):
        ap.add_argument(k, required=True)
    ap.add_argument("--odom"); ap.add_argument("--csi-baud", type=int, default=921600)
    ap.add_argument("--heading-deg", type=float, default=None); ap.add_argument("--posture", default="")
    ap.add_argument("--notes", default="")
    a = ap.parse_args()
    room = read_json(Path(a.study) / "rooms" / a.room / "room.json")
    w = AttemptWriter(a.study, a.room, a.trial, dict(operator=a.operator, participant=a.participant, heading_deg_actual=a.heading_deg,
                                                       posture_actual=a.posture, notes=a.notes, csi_port=a.csi, csi_baud=a.csi_baud,
                                                       lidar_port=a.lidar, odom_port=a.odom, room_geometry=room,
                                                       firmware=room.get("firmware"), channel=room.get("channel")))
    stop = threading.Event()
    threads = [threading.Thread(target=csi_reader, args=(a.csi, a.csi_baud, w, stop), daemon=True),
               threading.Thread(target=lidar_reader, args=(a.lidar, w, stop), daemon=True)]
    if a.odom:
        threads.append(threading.Thread(target=odom_reader, args=(a.odom, w, stop), daemon=True))
    for th in threads:
        th.start()
    print(f"ATTEMPT {w.attempt} | {w.meta['trial']} | keys b s e d t x q", flush=True)
    try:
        for line in sys.stdin:
            k = line.strip()
            if k in ("b", "s", "e", "d", "t", "x", "q"):
                w.add_event(time.time(), k)
                print(f"  {k} at {time.strftime('%H:%M:%S')}  (CSI {len(w.csi)}, scans {len(w.scans)})", flush=True)
                if k == "q":
                    break
    except KeyboardInterrupt:
        w.add_event(time.time(), "x")
    finally:
        stop.set()
        time.sleep(0.5)
        f = w.finish()
        print(f"saved {f}  ->  run QC:  python -m scripts.real_esp32_v2.qc --study {a.study} --room {a.room} --attempt {w.attempt}", flush=True)


if __name__ == "__main__":
    main()

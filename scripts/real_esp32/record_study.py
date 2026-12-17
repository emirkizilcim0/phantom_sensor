"""Real-ESP32 study recorder (standalone; does NOT touch the installed inference system).

Saves RAW ESP32 CSI rows (all integers, host timestamps), RPLIDAR scans and optional odometry, plus operator event
marks, for ONE trial. No model runs during recording. Parsing to the corrected 'espressif' subcarrier layout happens
offline (qc_session.py / study conversion), so nothing depends on the installed v4 network's legacy layout.

    python scripts/real_esp32/record_study.py --room R01 --trial T007 --plan study/R01/plan.csv \
        --lidar COM3 --csi COM4 [--odom COM5] --out study/R01/sessions

Operator keys (type the letter, then Enter):  s = start listening at the current stop,  e = end listening,
d = driving started, x = abort trial (kept, flagged), q = finish trial and save.
"""
import argparse, csv, json, queue, re, sys, threading, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "slam")]


def main():
    ap = argparse.ArgumentParser()
    for k in ("--room", "--trial", "--plan", "--lidar", "--csi", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--odom")
    ap.add_argument("--csi-baud", type=int, default=921600)
    ap.add_argument("--operator", default="")
    a = ap.parse_args()
    trial = next(r for r in csv.DictReader(open(a.plan)) if r["trial"] == a.trial)
    room = json.loads((Path(a.plan).parent / "room.json").read_text())
    folder = Path(a.out) / a.trial
    if folder.exists():
        raise SystemExit(f"{folder} exists - never overwrite a recording")
    folder.mkdir(parents=True)
    meta = dict(schema="kiroshi_real_esp32_session_v1", room=a.room, trial=trial, room_geometry=room,
                started=time.strftime("%Y-%m-%d %H:%M:%S"), host_clock="time.time()", csi_port=a.csi, csi_baud=a.csi_baud,
                lidar_port=a.lidar, odom_port=a.odom, operator=a.operator, layout_for_parsing="espressif (offline)")
    (folder / "session.json").write_text(json.dumps(meta, indent=1))
    csi_rows, lidar_scans, odom, events = [], [], [], []
    stop = threading.Event()

    def csi_reader():
        import serial
        pat = re.compile(r"\[([-\d,\s]+)\]")
        with serial.Serial(a.csi, a.csi_baud, timeout=1) as ser:
            while not stop.is_set():
                line = ser.readline()
                t = time.time()
                m = pat.search(line.decode(errors="ignore"))
                if m:
                    vals = [int(v) for v in m.group(1).replace(" ", "").split(",") if v]
                    csi_rows.append((t, vals))

    def odom_reader():
        import serial
        with serial.Serial(a.odom, 115200, timeout=1) as ser:
            while not stop.is_set():
                p = ser.readline().decode(errors="ignore").split()
                if len(p) == 3 and p[0] == "ODOM":
                    try:
                        odom.append((time.time(), float(p[1]), float(p[2])))
                    except ValueError:
                        pass

    from lidar_slam import RPLidarScanSource
    lidar = RPLidarScanSource(a.lidar)
    lidar.start()
    threading.Thread(target=csi_reader, daemon=True).start()
    if a.odom:
        threading.Thread(target=odom_reader, daemon=True).start()
    keys = queue.Queue()
    threading.Thread(target=lambda: [keys.put((time.time(), l.strip())) for l in sys.stdin], daemon=True).start()
    print(f"Recording {a.room}/{a.trial}: {trial}. Keys: s/e/d/x/q + Enter", flush=True)
    try:
        while True:
            scan = lidar.get(timeout=0.5)
            if scan is not None:
                lidar_scans.append((scan.t, np.asarray(scan.angles_deg, np.float32), np.asarray(scan.dists_mm, np.float32)))
            while not keys.empty():
                t, k = keys.get()
                events.append((t, k))
                print(f"  event {k} at {t:.2f} ({len(csi_rows)} CSI rows, {len(lidar_scans)} scans)", flush=True)
                if k == "q":
                    raise KeyboardInterrupt
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        lidar.stop()
        n = max((len(v) for _, v in csi_rows), default=0)
        raw = np.zeros((len(csi_rows), n), np.int16)
        lens = np.array([len(v) for _, v in csi_rows], np.int32)
        for i, (_, v) in enumerate(csi_rows):
            raw[i, :len(v)] = v
        np.savez_compressed(folder / "csi_raw.npz", t=np.array([t for t, _ in csi_rows]), raw=raw, row_len=lens)
        if lidar_scans:
            np.savez_compressed(folder / "lidar_raw.npz", t=np.array([s[0] for s in lidar_scans]),
                                angles_deg=np.array([s[1] for s in lidar_scans], dtype=object),
                                dists_mm=np.array([s[2] for s in lidar_scans], dtype=object))
        if odom:
            np.savez(folder / "odom.npz", **dict(zip(("t", "distance_mm", "heading_deg"), np.array(odom).T)))
        (folder / "events.json").write_text(json.dumps([dict(t=t, key=k) for t, k in events], indent=1))
        print(f"saved {folder}: {len(csi_rows)} CSI rows, {len(lidar_scans)} scans, {len(events)} events", flush=True)


if __name__ == "__main__":
    main()

"""Real ESP32 localization pilot v2 (15 Dec 2026) - shared definitions. Study-only code: nothing here is imported by
the installed robot system, and the deployed readers (slam/lidar_slam.py, slam/robot_live.py) are unchanged.

Coordinate frames (one convention everywhere):
  ROUTE frame  origin = centre stop c, x = the robot's initial heading (s1 -> c), y = left, metres. Defined by the
               robot's OWN PLAN (start pose + planned leg length), so it is causal and available at deployment.
  START frame  the robot's SLAM frame: origin = s1 (start pose), heading 0 = initial heading. route = start - (leg, 0).
Surveyed marks (room.json) are LABELS / AUDIT ONLY and never enter model inputs.
"""
from __future__ import annotations

import gzip, hashlib, json, math, re
from pathlib import Path
import numpy as np

PROTOCOL_VERSION = "real_esp32_pilot_v2"
SUBCARRIERS = list(range(6, 32)) + list(range(33, 59))           # 52 L-LTF data subcarriers (project convention)
NULL_BYTES = list(range(0, 12)) + [64, 65] + list(range(118, 128))
FS_CSI, LISTEN_S, SCAN_HZ = 100.0, 10.0, 5.5
GRID, CELL = 64, 0.15
KINDS = ("occupied", "empty", "visible_passerby")
ACTIVITIES, ROUTES = ("B", "L"), ("straight", "L")
# esp-csi "csi_recv" CSV header (Espressif esp-csi examples); the data field is the quoted bracket list
ESP_FIELDS = ["type", "id", "mac", "rssi", "rate", "sig_mode", "mcs", "bandwidth", "smoothing", "not_sounding", "aggregation",
              "stbc", "fec_coding", "sgi", "noise_floor", "ampdu_cnt", "channel", "secondary_channel", "local_timestamp", "ant",
              "sig_len", "rx_state", "len", "first_word", "data"]
_BRACKET = re.compile(r"\[([-\d,\s]+)\]")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


# ------------------------------------------------------------------------------------------------ ESP32 CSI lines
def parse_line(line: str):
    """One serial line -> dict or None. Accepts the esp-csi CSV format (CSI_DATA,...,"[...]") and a bare bracket list.
    Returns header fields when present (rssi, channel, bandwidth, local_timestamp in microseconds, len, first_word)."""
    m = _BRACKET.search(line)
    if not m:
        return None
    try:
        vals = [int(v) for v in m.group(1).replace(" ", "").split(",") if v != ""]
    except ValueError:
        return None
    out = dict(data=vals, n=len(vals), format="bare")
    head = line[:m.start()].strip().rstrip('"').rstrip(",").split(",")
    if head and head[0].strip() == "CSI_DATA" and len(head) >= len(ESP_FIELDS) - 1:
        out["format"] = "esp-csi"
        for k, v in zip(ESP_FIELDS[:-1], head):
            out[k] = v.strip()
        for k in ("rssi", "channel", "bandwidth", "local_timestamp", "len", "first_word", "sig_mode", "secondary_channel"):
            try:
                out[k] = int(out[k])
            except (KeyError, ValueError):
                out[k] = None
    return out


def to_complex(vals, layout="espressif"):
    """Raw ESP32 buffer (ints) -> complex64 [52]. 'espressif': subcarrier k = (imag s[2k], real s[2k+1])."""
    s = np.asarray(vals, np.float32)
    k = np.asarray(SUBCARRIERS)
    if layout == "espressif":
        return (s[2 * k + 1] + 1j * s[2 * k]).astype(np.complex64)
    if layout == "legacy":
        return (s[2 * k] + 1j * s[2 * k - 1]).astype(np.complex64)
    raise ValueError(layout)


def fixture_row(real, imag):
    """Known raw fixture: a 128-value buffer encoding the given 52 complex values in the documented Espressif layout."""
    r = np.zeros(128, np.int16)
    k = np.asarray(SUBCARRIERS)
    r[2 * k + 1] = np.asarray(real, np.int16)
    r[2 * k] = np.asarray(imag, np.int16)
    return r


def layout_self_test():
    """I/Q ordering check against a known fixture (real = k, imag = -k): espressif parsing must recover it exactly and
    the legacy (one-byte-off) parsing must not."""
    k = np.asarray(SUBCARRIERS)
    row = fixture_row(k, -k)
    good = to_complex(row, "espressif")
    ok = np.array_equal(good.real, k) and np.array_equal(good.imag, -k)
    bad = to_complex(row, "legacy")
    return bool(ok and not (np.array_equal(bad.real, k) and np.array_equal(bad.imag, -k)))


# ------------------------------------------------------------------------------------------------ geometry
def route_from_start(xy_start, leg_m):
    return np.asarray(xy_start, float) - np.array([leg_m, 0.0])


def start_from_route(xy_route, leg_m):
    return np.asarray(xy_route, float) + np.array([leg_m, 0.0])


def planned_stops(route, leg_m):
    """Planned stop positions in the ROUTE frame (the robot's own plan)."""
    if route == "straight":
        return np.array([[-leg_m, 0.0], [0.0, 0.0], [leg_m, 0.0]])
    if route == "L":
        return np.array([[-leg_m, 0.0], [0.0, 0.0], [0.0, leg_m]])
    raise ValueError(route)


def read_json(p):
    return json.loads(Path(p).read_text())


def write_json(p, obj, exclusive=False):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "x" if exclusive else "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=str)


def validate_room(room):
    """room.json schema (route frame, metres). Raises ValueError on any invalid geometry."""
    need = ("room", "building", "leg_m", "positions_route", "tx_route", "wall_material")
    for k in need:
        if k not in room:
            raise ValueError(f"room.json missing {k}")
    if not (0.8 <= float(room["leg_m"]) <= 2.0):
        raise ValueError("leg_m outside 0.8-2.0 m")
    P = room["positions_route"]
    if sorted(P) != [f"P{i}" for i in range(1, 9)]:
        raise ValueError("need exactly P1..P8")
    xy = np.array([P[f"P{i}"] for i in range(1, 9)], float)
    if xy.shape != (8, 2) or not np.isfinite(xy).all():
        raise ValueError("positions must be 8 finite (x, y)")
    d = np.linalg.norm(xy[:, None] - xy[None], axis=2) + np.eye(8) * 99
    if d.min() < 0.8:
        raise ValueError(f"marks closer than 0.8 m ({d.min():.2f} m)")
    for name, v in room["tx_route"].items():
        if len(v) != 2 or not np.all(np.isfinite(v)):
            raise ValueError(f"invalid Tx {name}")
    return xy

"""Multi-person sensing at run time (6 Dec): the same job as slam/person_fusion.py, for any number of people
(up to 4 counted), in smoke and other harsh conditions. Every decision is made by a trained network:

    scan cleaner (models/scan_cleaner.py)      which LiDAR returns are real (smoke, sun, dirt, mirrors removed);
                                               call ``clean`` BEFORE SLAM, so the map stays clean
    DR-SPAAM detector                           person-like shapes in the cleaned scan
    reference-free Wi-Fi network                P(person) + embedding while the robot stands still
    presence network (multi-person)             how many people, how many visible / hidden
    localization network (multi-person)         a heatmap with one peak per person, P(visible) per cell, and
                                                where each person was one scan ago (learned tracking)
    fusion network                              the final count from both networks' outputs

People reported = the strongest heatmap peaks, as many as the fusion network counts. Identities (bookkeeping):
each reported person's "where was I one scan ago" (predicted by the localization network) is looked up among the
previous scan's people (people unreported for up to ~2 s by their last position); the closest one within 2 m
passes its ID on, otherwise a new ID starts. There is no Kalman filter and no assignment algorithm.

The only setup inputs are where the robot starts and where the Tx is (as before).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from models.multi_frames import GRID_CH, JOINT, MAX_CANDIDATES, VEC_DIM
from models.tracking_common import CANVAS, CELL, Grid, lidar_planes, live_map, marker_planes, person_planes, place

EXTENT = 20.0
SOURCE = "AI"


def _resolve(path, ck):
    """Checkpoint paths stored as "slam_out/..." (relative to the project) work from any working folder."""
    p = Path(path)
    if p.is_absolute() or p.exists():
        return p
    for base in (Path(ck).parent, Path(__file__).resolve().parents[1]):
        if (base / p).exists():
            return base / p
    return p


class MultiPersonFusion:
    def __init__(self, checkpoints, start_xy, tx_xy, csi_checkpoint=None):
        import torch

        from models.csi_presence_free import ReferenceFreeCSI
        from models.lidar_person_detector import LidarPersonDetector
        from models.multi_person_nets import FUSION_CK, FusionMP, load_net
        from models.scan_cleaner import ScanCleaner

        ck = Path(checkpoints)
        self.torch = torch
        self.tx = np.asarray(tx_xy, float)[:2]
        self.cleaner = ScanCleaner(ck / "scan_cleaner.pt")
        f = torch.load(ck / "fusion_mp.pt", map_location="cpu", weights_only=True)
        # the person detector these networks were trained with (recorded in the fusion checkpoint since 7 Dec)
        self.lidar_model = LidarPersonDetector(_resolve(f.get("detector", ck / "lidar_person.pt"), ck))
        # the Wi-Fi network these networks were trained with (chosen on validation), unless told otherwise
        self.csi_net = ReferenceFreeCSI(_resolve(csi_checkpoint or f.get("csi", ck / "csi_presence_free.pt"), ck))
        self.presence = load_net("presence", ck / "presence_mp.pt")
        self.localization = load_net("localization", ck / "localization_mp.pt")
        self.fusion = FusionMP(int(f.get("hidden", 48))).eval()
        self.fusion.load_state_dict(f["weights"])
        self.nobody_bias = float(f["nobody_bias"])
        self.threshold = 0.5                       # P(someone) shown against 0.5 (the fusion's own decision)
        sx, sy = np.asarray(start_xy, float)[:2]
        self.grid = Grid((sx - EXTENT / 2, sy - EXTENT / 2, sx + EXTENT / 2, sy + EXTENT / 2))
        h, w = self.grid.shape
        self.canvas = max(CANVAS, int(np.ceil(max(h, w) / 8) * 8))
        self.crop = ((self.canvas - h) // 2, (self.canvas - w) // 2, h, w)
        self.cells = self.grid.centres.reshape(-1, 2)
        self.cell = CELL                               # map cell size (m), used by the pygame drawing
        self.hits = np.zeros(self.grid.shape, np.int32)
        self.free = np.zeros(self.grid.shape, np.int32)
        self.state_p = self.state_l = self.state_f = None
        self.csi, self.detection_score, self.best_candidate = None, None, None
        self.last_removed, self.last_raw, self.quality = None, None, (0.0, 0.0)
        self.people, self.tracks, self.next_id = [], [], 1
        # Identities: the learned linker (models/id_link.py) when it has passed its tests and is installed as
        # slam_out/id_link_installed.pt; otherwise the hand rule in _track.
        self.linker = None
        if (ck / "id_link_installed.pt").is_file():
            from models.id_link import load_linker
            self.linker = load_linker(ck / "id_link_installed.pt")
        self.probs = np.zeros(len(JOINT))
        self.probs[0] = 1.0
        self.p_person = self.p_presence_net = self.p_localization_net = 0.0
        self.belief = np.zeros(len(self.cells))

    # ------------------------------------------------------------------ LiDAR, before SLAM
    def clean(self, angles, dists, heading):
        """Raw RPLIDAR scan -> cleaned scan (false returns removed by the scan cleaner network)."""
        from models.lidar_person_detector import regular_scan
        from simulation.lidar_conditions import MAX_RANGE, to_rplidar
        r = regular_scan(angles, dists)
        rc, removed, _ = self.cleaner.clean(r, heading)
        self.last_raw, self.last_removed = r, removed
        self.quality = (float(removed.mean()), float((rc >= MAX_RANGE).mean()))
        return to_rplidar(rc)

    # ------------------------------------------------------------------ every LiDAR scan
    def scan(self, t, dt, angles, dists, robot, heading, moving):
        """``angles`` / ``dists``: the CLEANED scan (from ``clean``); ``robot`` / ``heading``: SLAM pose."""
        torch = self.torch
        from models.lidar_person_detector import to_world
        from models.multi_person_nets import fusion_features, peaks
        from simulation.lidar_conditions import beam_dirs

        robot = np.asarray(robot, float)[:2]
        xy, scores = self.lidar_model.candidates(angles, dists, heading)
        world = to_world(xy, robot, heading)[:MAX_CANDIDATES]
        cands = np.c_[world, scores[:MAX_CANDIDATES]] if len(world) else np.zeros((0, 3))
        self.detection_score = float(scores[0]) if len(scores) else None
        self.best_candidate = world[0].copy() if len(world) else None
        lidar = lidar_planes(self.grid, robot, heading, angles, dists)
        self.free += lidar[0]
        self.hits += lidar[1]
        removed_plane = np.zeros(self.grid.shape, np.float32)
        if self.last_removed is not None and self.last_removed.any():
            d = beam_dirs(heading)[self.last_removed]
            rr, cc, ok = self.grid.index(robot[:2] + d * np.minimum(self.last_raw[self.last_removed], 10.0)[:, None])
            removed_plane[rr[ok], cc[ok]] = 1
        streaming = self.csi is not None and self.csi["vec"] is not None
        frame = np.concatenate([live_map(self.hits, self.free), lidar.astype(np.float32), person_planes(self.grid, cands),
                                marker_planes(self.grid, robot, self.tx, self.csi["rx"] if streaming else None),
                                removed_plane[None]])
        vec = np.zeros(VEC_DIM, np.float32)
        if streaming:
            vec[:11] = self.csi["vec"][:11]
        vec[11] = float(moving)
        vec[12:14] = self.quality
        g = torch.from_numpy(place(frame, self.canvas, self.crop[0], self.crop[1]))[None, None]
        v = torch.from_numpy(vec)[None, None]
        top, left, h, w = self.crop
        with torch.no_grad():
            pl, self.state_p = self.presence(g, v, self.state_p)
            (center, off, vis, disp), self.state_l = self.localization(g, v, self.state_l)
            center, off = center[0, 0, top:top + h, left:left + w], off[0, 0, :, top:top + h, left:left + w]
            vis, disp = vis[0, 0, top:top + h, left:left + w], disp[0, 0, :, top:top + h, left:left + w]
            pk = peaks(center, off, vis, disp, self.grid.origin, k=8)
            x = torch.from_numpy(fusion_features(pl[0, 0], pk, vec))[None, None]
            fl, self.state_f = self.fusion(x, self.state_f)
            fl = fl[0, 0].clone()
            fl[0] += self.nobody_bias
        self.probs = torch.softmax(fl, 0).numpy()
        self.p_person = float(1 - self.probs[0])
        self.p_presence_net = float(1 - torch.softmax(pl[0, 0].float(), 0)[0])
        self.p_localization_net = float(pk[0, 2]) if len(pk) else 0.0
        self.belief = torch.sigmoid(center.float()).numpy().ravel()
        n = sum(JOINT[int(fl.argmax())])
        if self.linker is not None:
            ids = self.linker.step(pk[:n])
            self.people = [dict(id=i, xy=p[:2].astype(float), score=float(p[2]), p_visible=float(p[3]))
                           for i, p in zip(ids, pk[:n])]
        else:
            self._track(pk[:n])

    LINK_M, MEMORY_SCANS = 2.0, 11                    # measured on validation (6 Dec): 2 m, ~2 s memory

    def _track(self, pk):
        """IDs (bookkeeping only; whether and where people are is decided by the networks). Each reported
        person is linked to a person of the previous scans: to the network's own "where was this person one scan
        ago" for people reported last scan, to the last position for people unreported for up to ~2 s; closest
        pairs first, within 2 m. Validation (6 Dec): 10.5 ID switches per person-minute instead of 15.0 with a
        1 m / no-memory rule, 4.8 instead of 12 IDs per person appearance."""
        ids = [None] * len(pk)
        free = set(range(len(self.tracks)))
        cand = []
        for a, p in enumerate(pk):
            for j, t in enumerate(self.tracks):
                ref = p[4:6] if t["age"] == 0 else p[:2]
                d = float(np.linalg.norm(t["xy"] - ref))
                if d < self.LINK_M:
                    cand.append((d, a, j))
        for d, a, j in sorted(cand):
            if ids[a] is None and j in free:
                ids[a] = self.tracks[j]["id"]
                free.discard(j)
        new = []
        for a, p in enumerate(pk):
            if ids[a] is None:
                ids[a], self.next_id = self.next_id, self.next_id + 1
            new.append(dict(id=ids[a], xy=p[:2].astype(float), score=float(p[2]), p_visible=float(p[3]), age=0))
        kept = [dict(t, age=t["age"] + 1) for j, t in enumerate(self.tracks)
                if j in free and t["age"] + 1 <= self.MEMORY_SCANS]
        self.tracks = new + kept
        self.people = new

    # ------------------------------------------------------------------ Wi-Fi (robot still)
    def csi_start(self, rx_xy, empty_packets=None):
        self.csi = dict(rx=np.asarray(rx_xy, float)[:2], vec=None, score=None, person=False)

    def csi_window(self, t, window):
        from models.csi_presence_free import band_powers
        p, emb = self.csi_net(window)
        self.csi.update(vec=np.r_[1.0, p, emb].astype(np.float32), score=p, person=p >= self.csi_net.threshold,
                        bands=band_powers(window))
        return p

    def csi_stop(self):
        self.csi = None

    # ------------------------------------------------------------------ the answer
    def report(self, t, robot):
        robot = np.asarray(robot, float)[:2]
        people = [dict(p, status="LoS" if p["p_visible"] >= 0.5 else "NLoS",
                       dist=float(np.linalg.norm(p["xy"] - robot))) for p in self.people]
        first = people[0] if people else None
        v, h = JOINT[int(np.argmax(self.probs))]
        return dict(status=first["status"] if first else "none", source=SOURCE if first else "",
                    est=first["xy"] if first else None, dist=first["dist"] if first else None, spread=None,
                    region=None, mass=None, probs=self.probs.copy(), p_visible=first["p_visible"] if first else 0.0,
                    p_person=self.p_person, p_presence_net=self.p_presence_net,
                    p_localization_net=self.p_localization_net, people=people, count=len(people),
                    count_visible=v, count_hidden=h, scan_removed=self.quality[0])

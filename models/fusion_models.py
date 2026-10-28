"""
fusion_model.py: Combines human presence detection and localization to determine
LoS (Line-of-Sight) and NLoS (Non-Line-of-Sight) conditions for the Tx-Rx link.

Usage:
    from fusion_model import FusionModel
    
    model = FusionModel(det_ckpt="human_detector.pt", loc_ckpt="localization_3do.pt", 
                        tx_pos=(0, 2), rx_pos=(6, 2))
    model.calibrate(empty_room_packets)
    
    result = model.push(amp52)
    if result:
        print(f"Human: {result['present']}, Pos: {result['xy_world']}, Link: {result['link_status']}")
"""

import numpy as np
import torch

# Import from your existing modules
from human_detector import StreamingDetector, load_checkpoint
from train_localization import (
    CsiLocalizer, Frame, csi_features, decode, load_calibration
)


class FusionModel:
    def __init__(self, det_ckpt, loc_ckpt, bg=None, tx_pos=(0.0, 2.0), rx_pos=(6.0, 2.0), 
                 threshold_pres=0.5, threshold_loc=0.5):
        """
        tx_pos, rx_pos: Coordinates in the 3DO room frame (or SLAM world frame if you transform them).
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 1. Load Presence Detector
        self.det_model, self.det_cfg, _ = load_checkpoint(det_ckpt, self.device)
        self.det_window = int(self.det_cfg["window"])
        self.det_norm = self.det_cfg["norm"]
        self.det_stats = self.det_cfg.get("stats")
        
        # 2. Load Localizer
        ck = torch.load(loc_ckpt, map_location=self.device)
        self.loc_cfg = ck["config"]
        self.frame = Frame.from_dict(self.loc_cfg["frame"])
        self.loc_window = int(self.loc_cfg["window"])
        self.loc_model = CsiLocalizer(self.frame.grid).to(self.device)
        self.loc_model.load_state_dict(ck["model"])
        self.loc_model.eval()
        
        # 3. Baseline for Localizer (bg_train)
        self.bg = bg  # Must be provided or derived beforehand
        
        # 4. Geometry
        self.tx = np.array(tx_pos, dtype=float)
        self.rx = np.array(rx_pos, dtype=float)
        
        # 5. Buffers
        self.max_window = max(self.det_window, self.loc_window)
        self.buf = []
        
        # Thresholds
        self.threshold_pres = threshold_pres
        self.threshold_loc = threshold_loc
        
        # To compute LoS/NLoS
        self.human_radius = 0.4  # meters (approximate width of a human)

    def calibrate(self, empty_room_packets):
        """empty_room_packets: [N, 52] amplitude from an empty room."""
        if self.bg is None:
            self.bg = np.mean(empty_room_packets, axis=0).astype(np.float32)
        print("[fusion] Calibrated empty room baseline.")

    def push(self, amp52):
        """
        Feed one CSI packet [52].
        Returns None if buffer not full, else a dict with results.
        """
        self.buf.append(np.asarray(amp52, dtype=np.float32))
        if len(self.buf) > self.max_window:
            self.buf.pop(0)
            
        if len(self.buf) < self.max_window:
            return None

        # --- 1. Presence Detection ---
        det_win = np.stack(self.buf[-self.det_window:])
        x_det = self._normalize(det_win)
        x_det_t = torch.from_numpy(x_det[None, None]).to(self.device)
        
        with torch.no_grad():
            logits_det = self.det_model(x_det_t)
            prob_pres = float(torch.softmax(logits_det, dim=1)[0, 1]) # P(person)
            
        is_present = prob_pres >= self.threshold_pres
        
        result = {
            "present": is_present,
            "prob_present": prob_pres,
            "xy_room": (np.nan, np.nan),
            "link_status": "LoS (Empty)" if not is_present else "Unknown"
        }
        
        if not is_present or self.bg is None:
            return result

        # --- 2. Localization ---
        loc_win = np.stack(self.buf[-self.loc_window:])
        x_loc = csi_features(loc_win, self.bg)[None] # [1, 2, 52, T]
        x_loc_t = torch.from_numpy(x_loc).to(self.device)
        
        with torch.no_grad():
            logits_loc, pres_loc = self.loc_model(x_loc_t)
            prob_loc = float(torch.sigmoid(pres_loc)[0])
            xy_room = decode(logits_loc, self.frame)[0]
            
        result["xy_room"] = xy_room
        result["prob_loc"] = prob_loc
        
        # --- 3. LoS / NLoS Geometry ---
        # Calculate perpendicular distance from human to the Tx-Rx line
        dist = self._dist_point_to_segment(xy_room, self.tx, self.rx)
        
        if dist < self.human_radius:
            result["link_status"] = "NLoS (Blocked)"
        else:
            result["link_status"] = "LoS (Clear)"
            
        result["dist_to_link"] = dist
        
        return result

    def _normalize(self, win):
        """Replicates human_detector.py normalization."""
        from csi_datasets import normalize_window
        return normalize_window(win, self.det_norm, self.det_stats)

    @staticmethod
    def _dist_point_to_segment(p, a, b):
        """Shortest distance from point p to line segment ab."""
        ap = p - a
        ab = b - a
        t = np.dot(ap, ab) / (np.dot(ab, ab) + 1e-9)
        t = np.clip(t, 0.0, 1.0)
        projection = a + t * ab
        return np.linalg.norm(p - projection)
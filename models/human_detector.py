"""
human_detector.py: the CSI human-presence model, its metrics, checkpoints and a streaming (real-time) wrapper.

    ESP32 CSI window [B, 1, 52 subcarriers, T packets]
        -> CSISignalExtractor (Conv -> CBAM -> Conv -> GRU, the SAME encoder used inside LocalizationNet)
        -> Dropout -> Linear -> logits [B, n_classes]
    task 'presence': 2 classes (empty / person).   task 'activity': 4 classes (background / walking / sitting / lying).
    The presence score for BOTH tasks is P(person) = 1 - P(background).

The metrics are plain numpy, so they work (and are unit-tested) without PyTorch.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from csi_datasets import normalize_window, parse_csi_row

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = None


# ====================================================================== metrics (numpy only)
def roc_auc(y: np.ndarray, score: np.ndarray) -> float:
    """Area under the ROC curve (rank-sum formula, ties averaged). nan if only one class is present."""
    y, score = np.asarray(y).astype(int), np.asarray(score, dtype=np.float64)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    uniq, inv, counts = np.unique(score, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2.0)[inv]
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def binary_report(y: np.ndarray, score: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y = np.asarray(y).astype(int)
    pred = (np.asarray(score) >= threshold).astype(int)
    tp, fp = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
    tn, fn = int(((pred == 0) & (y == 0)).sum()), int(((pred == 0) & (y == 1)).sum())
    rec = tp / max(tp + fn, 1)                       # detection rate on windows WITH a person
    far = fp / max(fp + tn, 1)                       # false-alarm rate on EMPTY windows
    prec = tp / max(tp + fp, 1)
    return {"n": len(y), "n_person": int(y.sum()), "auc": roc_auc(y, score), "threshold": float(threshold),
            "accuracy": (tp + tn) / max(len(y), 1), "balanced_acc": 0.5 * (rec + (1 - far)),
            "recall": rec, "false_alarm_rate": far, "precision": prec,
            "f1": 2 * prec * rec / max(prec + rec, 1e-9), "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def best_threshold(y: np.ndarray, score: np.ndarray, n_grid: int = 200) -> float:
    """Threshold on P(person) that maximises F1 (choose it on VALIDATION data, never on test data)."""
    cand = np.unique(np.quantile(score, np.linspace(0.01, 0.99, n_grid)))
    f1 = [binary_report(y, score, t)["f1"] for t in cand]
    return float(cand[int(np.argmax(f1))])


def threshold_at_far(y: np.ndarray, score: np.ndarray, far: float = 0.05) -> float:
    """Smallest threshold whose false-alarm rate on empty windows is <= far."""
    neg = np.sort(np.asarray(score)[np.asarray(y) == 0])
    if len(neg) == 0:
        return 0.5
    return float(neg[min(int(np.ceil((1 - far) * len(neg))), len(neg) - 1)] + 1e-9)


def multiclass_report(y: np.ndarray, pred: np.ndarray, n_classes: int) -> Dict[str, object]:
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y, pred):
        cm[int(t), int(p)] += 1
    recall = cm.diagonal() / np.maximum(cm.sum(1), 1)
    prec = cm.diagonal() / np.maximum(cm.sum(0), 1)
    f1 = 2 * prec * recall / np.maximum(prec + recall, 1e-9)
    return {"accuracy": float(cm.trace() / max(cm.sum(), 1)), "macro_f1": float(f1.mean()),
            "per_class_recall": recall.tolist(), "confusion": cm.tolist()}


def smooth_per_sequence(score: np.ndarray, seq_ids: np.ndarray, k: int) -> np.ndarray:
    """Moving average of the last k window scores inside each recording (what a real-time system would do)."""
    if k <= 1:
        return score
    out = np.empty_like(score, dtype=np.float64)
    for sid in np.unique(seq_ids):
        m = np.flatnonzero(seq_ids == sid)
        c = np.cumsum(np.insert(score[m].astype(np.float64), 0, 0.0))
        idx = np.arange(1, len(m) + 1)
        lo = np.maximum(idx - k, 0)
        out[m] = (c[idx] - c[lo]) / (idx - lo)
    return out


# ====================================================================== model (needs torch)
if torch is not None:
    from csi_signal_extractor import CSISignalExtractor

    class HumanDetector(nn.Module):
        def __init__(self, n_classes: int = 2, in_channels: int = 1, feature_dim: int = 128, dropout: float = 0.3):
            super().__init__()
            self.encoder = CSISignalExtractor(in_channels=in_channels, feature_dim=feature_dim)
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(feature_dim, n_classes))

        def forward(self, x: "torch.Tensor") -> "torch.Tensor": # type: ignore
            return self.head(self.encoder(x))                      # [B, 1, 52, T] -> [B, n_classes]

    @torch.no_grad()
    def predict(model, loader, device) -> Tuple[np.ndarray, np.ndarray]:
        """Softmax probabilities [N, C] and labels [N] for every window of `loader` (order preserved)."""
        model.eval()
        probs, ys = [], []
        for x, y in loader:
            probs.append(torch.softmax(model(x.to(device)), dim=1).cpu().numpy())
            ys.append(np.asarray(y))
        return np.concatenate(probs), np.concatenate(ys)

    def save_checkpoint(path: str, model: "nn.Module", config: Dict, threshold: float) -> None: # type: ignore
        """config must hold plain python types only (lists/floats/str) so torch.load(weights_only=True) works."""
        torch.save({"model": model.state_dict(), "config": config, "threshold": float(threshold)}, path)

    def load_checkpoint(path: str, device) -> Tuple["nn.Module", Dict, float]:  # type: ignore
        ck = torch.load(path, map_location=device)
        cfg = ck["config"]
        model = HumanDetector(cfg["n_classes"], 1).to(device)
        model.load_state_dict(ck["model"])
        model.eval()
        return model, cfg, float(ck["threshold"])

    def transfer_encoder(dst_encoder: "nn.Module", ckpt_path: str, device="cpu"):  # type: ignore
        """
        Copy the trained CSI encoder weights into another CSISignalExtractor, e.g. LocalizationNet().csi_enc.
        Tensors whose shape differs (the first conv: this model has 1 input channel, LocalizationNet uses 2) stay
        randomly initialised. Returns the names of the tensors that were NOT copied.
        """
        ck = torch.load(ckpt_path, map_location=device)
        src = {k[len("encoder."):]: v for k, v in ck["model"].items() if k.startswith("encoder.")}
        dst = dst_encoder.state_dict()
        copied = {k: v for k, v in src.items() if k in dst and dst[k].shape == v.shape}
        dst.update(copied)
        dst_encoder.load_state_dict(dst)
        return sorted(set(dst) - set(copied))

    class StreamingDetector:
        """
        Real-time wrapper: feed packets one by one, get P(person) every `hop` packets once `window` packets are in.
            det = StreamingDetector("human_detector.pt")
            p = det.push_raw(esp32_csi_int_list)      # or det.push_amplitude(np.abs(complex_52))
            if p is not None and det.is_person(p): ...
        push_raw() uses the 3DO packet layout (L-LTF first). If your own firmware orders the CSI buffer differently,
        convert it to amplitude over the same 52 subcarriers yourself and call push_amplitude().
        """

        def __init__(self, ckpt: str, device: Optional[str] = None, hop: int = 25, smooth: int = 3):
            self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
            self.model, self.cfg, self.threshold = load_checkpoint(ckpt, self.device)
            self.window = int(self.cfg["window"])
            self.buf: deque = deque(maxlen=self.window)
            self.hop, self._since = hop, 0
            self.history: deque = deque(maxlen=max(smooth, 1))

        def push_amplitude(self, amp52: np.ndarray) -> Optional[float]:
            self.buf.append(np.asarray(amp52, dtype=np.float32))
            self._since += 1
            if len(self.buf) < self.window or self._since < self.hop:
                return None
            self._since = 0
            x = normalize_window(np.stack(self.buf), self.cfg["norm"], self.cfg.get("stats"))
            with torch.no_grad():
                p = torch.softmax(self.model(torch.from_numpy(x)[None, None].to(self.device)), dim=1)[0]
            self.history.append(float(1.0 - p[0]))
            return float(np.mean(self.history))

        def push_raw(self, raw_ints: Sequence[float]) -> Optional[float]:
            return self.push_amplitude(np.abs(parse_csi_row(raw_ints)))

        def is_person(self, p: float) -> bool:
            return p >= self.threshold
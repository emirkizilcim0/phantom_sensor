"""
presence_fusion.py: combine the HumanDetector and the localizer's own presence head.

Each model reports a probability and has its own validated threshold. Raw
probabilities are not comparable (different windows, different normalisation,
different training sets), so each score is first turned into a margin:

    margin_i = logit(p_i) - logit(thr_i)        (0 == exactly at that model's threshold)

The margins are combined with a weighted mean. Consequences:
  * both agree      -> confident decision
  * one is borderline, the other confident -> the confident one decides
  * both are confident but disagree        -> the more trusted model (the detector,
                                              which saw device-interference negatives) wins
  * one source is missing or stale         -> the other runs alone (degraded mode)

A small hysteresis band plus EMA smoothing stops the output flickering.

VETO RULE: if the localizer is extremely sure the room is empty (p_loc < veto_threshold),
the output is forced to "absent" immediately, whatever the detector says. This stops a detector
false positive (e.g. a fan) from creating a track. The veto only ever turns presence OFF; it never
turns it on.

Detector input: pass a probability (update_detector(prob=..., thr=...)) whenever you have one.
A bare bool is supported but carries only +/- hard_margin, so it is deliberately a weak vote.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional
import math


def logit(p: float, eps: float = 1e-4) -> float:
    p = min(max(float(p), eps), 1.0 - eps)
    return math.log(p / (1.0 - p))


def margin(p, thr, cap=None):
    m = logit(p) - logit(thr)
    return m if cap is None else max(-cap, min(cap, m))

@dataclass
class FusionConfig:
    w_det: float = 0.6       # detector: multi-day + hard-negative trained -> trusted more
    w_loc: float = 0.4
    ema: float = 0.5         # 0 = no smoothing; margin_s = ema*old + (1-ema)*new
    on_margin: float = 0.25  # fused margin needed to switch ON
    off_margin: float = 0.25 # fused margin (negative) needed to switch OFF
    det_ttl: int = 8         # localizer updates a detector score stays valid for
    hard_margin: float = 2.0 # margin assigned to a bare bool detector decision (weak on purpose)
    veto_threshold: float = 0.05 # if localizer prob is below this, it vetoes the detector
    max_margin: float = 4.0 # margins are clipped to [-max_margin, +max_margin] to avoid extreme values


class PresenceFusion:
    def __init__(self, cfg: Optional[FusionConfig] = None, loc_thr: float = 0.5, det_thr: float = 0.5):
        self.cfg, self.loc_thr, self.det_thr = cfg or FusionConfig(), float(loc_thr), float(det_thr)
        self._det_margin: Optional[float] = None
        self._det_age = 0
        self._m_s: Optional[float] = None
        self.present = False

    def reset(self) -> None:
        self._det_margin, self._det_age, self._m_s, self.present = None, 0, None, False

    def update_detector(self, prob: Optional[float] = None, thr: Optional[float] = None, decision: Optional[bool] = None) -> None:
        """Feed a detector result. Give a probability (preferred) or a bare bool decision."""
        if prob is not None:
            self._det_margin = margin(prob, self.det_thr if thr is None else thr)
        elif decision is not None:
            self._det_margin = self.cfg.hard_margin if decision else -self.cfg.hard_margin
        else:
            return
        self._det_age = 0

    def update(self, p_loc: float) -> Dict[str, object]:
        """Call once per localizer window. Returns the decision and why."""
        c = self.cfg
        m_loc = margin(p_loc, self.loc_thr)
        self._det_age += 1
        det_ok = self._det_margin is not None and self._det_age <= c.det_ttl

        # --- VETO RULE: localizer is certain the room is empty -> absent, now ---
        if p_loc < c.veto_threshold:
            self._m_s, self.present = m_loc, False       # also drop smoothing memory so it cannot linger
            return {"present": False, "margin": float(m_loc), "mode": "localizer_veto",
                    "m_det": float(self._det_margin) if det_ok else None, "m_loc": float(m_loc)}

        if det_ok:
            m = (c.w_det * self._det_margin + c.w_loc * m_loc) / (c.w_det + c.w_loc)
            mode = "fused"
        else:
            m, mode = m_loc, "localizer_only"

        self._m_s = m if self._m_s is None else c.ema * self._m_s + (1.0 - c.ema) * m
        if self.present and self._m_s < -c.off_margin:
            self.present = False
        elif not self.present and self._m_s > c.on_margin:
            self.present = True
        return {"present": self.present, "margin": float(self._m_s), "mode": mode,
                "m_det": float(self._det_margin) if det_ok else None, "m_loc": float(m_loc)}

    
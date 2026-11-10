"""
safe_adaptation.py: adapt presence and localization networks from TEACHER pseudo-labels.
"""
from collections import deque
import torch
import torch.nn as nn
import torch.nn.functional as F


def presence_probability(logits):
    return 1.0 - torch.softmax(logits, dim=1)[:, 0]


class ReplayTrustAdapter:
    def __init__(self, model, scope="bn", replay=64, trust_rel=0.05, abs_floor=0.01, lr=1e-4, every=8,
                 min_batch=16, smoothing=0.05, out_to_prob=presence_probability):
        self.model, self.replay_n, self.trust_rel, self.abs_floor = model, replay, trust_rel, abs_floor
        self.every, self.min_batch, self.smoothing, self.out_to_prob = every, min_batch, smoothing, out_to_prob
        self.buf = deque(maxlen=replay)
        self.n, self.last_loss, self.steps = 0, float("nan"), 0
        model.eval()
        
        bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
        lins = [m for m in model.modules() if isinstance(m, nn.Linear)]
        mods = (bns if "bn" in scope else []) + (lins[-1:] if "head" in scope else [])
        self.params = [p for m in mods for p in (m.weight, m.bias) if p is not None]
        
        for p in model.parameters():
            p.requires_grad_(False)
        for p in self.params:
            p.requires_grad_(True)
            
        self.anchor = [p.detach().clone() for p in self.params]
        self.delta = [torch.clamp(trust_rel * a.abs(), min=abs_floor) for a in self.anchor]
        self.opt = torch.optim.Adam(self.params, lr=lr) if self.params else None

    def add(self, x, label):
        if label is not None:
            self.buf.append((x.detach(), float(label)))
        self.n += 1
        if self.opt is not None and self.n % self.every == 0 and len(self.buf) >= self.min_batch:
            self._step()

    def _step(self):
        xb = torch.cat([b[0] for b in self.buf])
        y = torch.tensor([b[1] for b in self.buf], device=xb.device)
        y = y * (1.0 - self.smoothing) + 0.5 * self.smoothing
        
        was_training = self.model.training
        bns = [m for m in self.model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
        bns_momentum = [m.momentum for m in bns]
        
        self.model.train()
        for m in bns: m.momentum = 0.0
            
        p = self.out_to_prob(self.model(xb)).clamp(1e-6, 1 - 1e-6)
        loss = F.binary_cross_entropy(p, y)
        
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        
        for m, mom in zip(bns, bns_momentum): m.momentum = mom
        if not was_training: self.model.eval()
        
        with torch.no_grad():
            for p_, a, d in zip(self.params, self.anchor, self.delta):
                p_.copy_(torch.max(torch.min(p_, a + d), a - d))
        self.last_loss, self.steps = float(loss), self.steps + 1

    def drift(self):
        if not self.params: return 0.0
        return max(float(((p.detach() - a).abs() / d).max()) for p, a, d in zip(self.params, self.anchor, self.delta))


class LocalizerReplayTrustAdapter:
    """Adapts the spatial heatmap model using pseudo-labels (Fingerprint coordinates)."""
    def __init__(self, model, frame, replay=64, trust_rel=0.05, abs_floor=0.01, lr=1e-4, every=8, min_batch=16):
        self.model, self.frame = model, frame
        self.replay_n, self.trust_rel, self.abs_floor = replay, trust_rel, abs_floor
        self.every, self.min_batch = every, min_batch
        self.buf = deque(maxlen=replay)
        self.n, self.last_loss, self.steps = 0, float("nan"), 0
        model.eval()
        
        bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
        self.params = [p for m in bns for p in (m.weight, m.bias) if p is not None]
        
        for p in model.parameters():
            p.requires_grad_(False)
        for p in self.params:
            p.requires_grad_(True)
            
        self.anchor = [p.detach().clone() for p in self.params]
        self.delta = [torch.clamp(trust_rel * a.abs(), min=abs_floor) for a in self.anchor]
        self.opt = torch.optim.Adam(self.params, lr=lr) if self.params else None

    def add(self, x, target_xy):
        if target_xy is not None:
            self.buf.append((x.detach(), target_xy))
        self.n += 1
        if self.opt is not None and self.n % self.every == 0 and len(self.buf) >= self.min_batch:
            self._step()

    def _step(self):
        from models.train_localization import localization_loss
        xb = torch.cat([b[0] for b in self.buf])
        yb_xy = torch.tensor([b[1] for b in self.buf], dtype=torch.float32).to(xb.device)
        yb_pres = torch.ones(len(self.buf), dtype=torch.float32).to(xb.device) # Assume present
        
        was_training = self.model.training
        bns = [m for m in self.model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
        bns_momentum = [m.momentum for m in bns]
        
        self.model.train()
        for m in bns: m.momentum = 0.0
            
        logits, pres = self.model(xb)
        loss, _ = localization_loss(logits, pres, yb_pres, yb_xy, self.frame, sigma_m=0.5, pos_weight=1.0)
        
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        
        for m, mom in zip(bns, bns_momentum): m.momentum = mom
        if not was_training: self.model.eval()
        
        with torch.no_grad():
            for p_, a, d in zip(self.params, self.anchor, self.delta):
                p_.copy_(torch.max(torch.min(p_, a + d), a - d))
        self.last_loss, self.steps = float(loss), self.steps + 1

    def drift(self):
        if not self.params: return 0.0
        return max(float(((p.detach() - a).abs() / d).max()) for p, a, d in zip(self.params, self.anchor, self.delta))
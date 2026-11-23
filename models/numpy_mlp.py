"""Small multilayer perceptron in plain NumPy: forward pass, backpropagation and AdamW.

The layer layout is the one ``models.csi_mlp.mlp`` builds in PyTorch
(Linear-SiLU-Linear-SiLU-Linear), and the weights are stored under the same state-dict
keys as that ``torch.nn.Sequential`` ("0.weight", "0.bias", "2.weight", ...).
"""
from __future__ import annotations

import numpy as np


def silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def silu_grad(x):
    s = 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))
    return s * (1.0 + x * (1.0 - s))


def log_softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def softmax(z):
    return np.exp(log_softmax(z))


class MLP:
    """Fully connected network with SiLU activations."""

    def __init__(self, sizes, seed=0):
        rng = np.random.default_rng(seed)
        self.sizes = [int(s) for s in sizes]
        self.weights, self.biases = [], []
        for fan_in, fan_out in zip(self.sizes[:-1], self.sizes[1:]):
            bound = 1.0 / np.sqrt(fan_in)                      # same range as torch.nn.Linear
            self.weights.append(rng.uniform(-bound, bound, (fan_out, fan_in)))
            self.biases.append(rng.uniform(-bound, bound, fan_out))

    @property
    def parameter_count(self):
        return int(sum(w.size + b.size for w, b in zip(self.weights, self.biases)))

    def forward(self, x, cache=False):
        h = np.asarray(x, dtype=np.float64)
        steps = []
        last = len(self.weights) - 1
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = h @ w.T + b
            if cache:
                steps.append((h, z))
            h = z if i == last else silu(z)
        return (h, steps) if cache else h

    def backward(self, steps, grad_out):
        """Gradients of the loss w.r.t. every weight and bias, given dLoss/dOutput."""
        grads_w, grads_b = [None] * len(self.weights), [None] * len(self.weights)
        g = grad_out
        for i in range(len(self.weights) - 1, -1, -1):
            h, z = steps[i]
            if i != len(self.weights) - 1:
                g = g * silu_grad(z)
            grads_w[i] = g.T @ h
            grads_b[i] = g.sum(axis=0)
            g = g @ self.weights[i]
        return grads_w, grads_b

    def state_dict(self):
        out = {}
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            out[f"{2 * i}.weight"] = w.astype(np.float32)
            out[f"{2 * i}.bias"] = b.astype(np.float32)
        return out

    @classmethod
    def from_state_dict(cls, state):
        count = len([k for k in state if k.endswith(".weight")])
        weights = [np.asarray(state[f"{2 * i}.weight"], dtype=np.float64) for i in range(count)]
        net = cls([weights[0].shape[1]] + [w.shape[0] for w in weights])
        net.weights = weights
        net.biases = [np.asarray(state[f"{2 * i}.bias"], dtype=np.float64) for i in range(count)]
        return net


class AdamW:
    def __init__(self, net, lr=2e-3, weight_decay=0.05, betas=(0.9, 0.999), eps=1e-8):
        self.net, self.lr, self.weight_decay, self.betas, self.eps = net, lr, weight_decay, betas, eps
        self.m = [np.zeros_like(p) for p in net.weights + net.biases]
        self.v = [np.zeros_like(p) for p in net.weights + net.biases]
        self.t = 0

    def step(self, grads_w, grads_b):
        self.t += 1
        b1, b2 = self.betas
        params = self.net.weights + self.net.biases
        decay = [True] * len(self.net.weights) + [False] * len(self.net.biases)
        for p, g, m, v, d in zip(params, grads_w + grads_b, self.m, self.v, decay):
            m *= b1
            m += (1 - b1) * g
            v *= b2
            v += (1 - b2) * g * g
            if d:
                p *= 1 - self.lr * self.weight_decay
            p -= self.lr * (m / (1 - b1 ** self.t)) / (np.sqrt(v / (1 - b2 ** self.t)) + self.eps)


def cross_entropy(logits, targets, weights=None):
    """Mean weighted cross-entropy for soft or one-hot targets; returns (loss, dLoss/dLogits)."""
    logp = log_softmax(logits)
    w = np.ones(len(logits)) if weights is None else np.asarray(weights, dtype=np.float64)
    loss = float(-(w * (targets * logp).sum(axis=1)).sum() / w.sum())
    grad = (np.exp(logp) * targets.sum(axis=1, keepdims=True) - targets) * (w / w.sum())[:, None]
    return loss, grad


def train_classifier(x, targets, *, sizes, weights=None, epochs=60, batch=64, lr=2e-3,
                     weight_decay=0.05, noise=0.1, seed=0):
    """Fit an MLP with mini-batch AdamW for a fixed number of epochs.

    ``targets`` are rows of class probabilities (one-hot or soft), ``weights`` optional
    per-sample weights, ``noise`` the standard deviation of Gaussian noise added to the
    (standardised) inputs of every batch. Returns ``(network, history)``.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    weights = np.ones(len(x)) if weights is None else np.asarray(weights, dtype=np.float64)
    net = MLP([x.shape[1], *sizes, targets.shape[1]], seed=seed)
    optim = AdamW(net, lr=lr, weight_decay=weight_decay)
    history = []
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(x))
        running = 0.0
        for start in range(0, len(x), batch):
            ids = order[start:start + batch]
            logits, steps = net.forward(x[ids] + noise * rng.standard_normal((len(ids), x.shape[1])), cache=True)
            loss, grad = cross_entropy(logits, targets[ids], weights[ids])
            optim.step(*net.backward(steps, grad))
            running += loss * len(ids)
        history.append(dict(epoch=epoch, train_loss=running / len(x)))
    return net, history

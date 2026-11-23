"""Room-agnostic, multi-link CSI localizer: one shared network scores every floor cell per link.

    python -m models.domain_localizer

Why several links: with one Tx/Rx pair and amplitude-only CSI, a person anywhere on an
ellipse around the pair (and its mirror image across the link) changes the CSI in almost
the same way, so one link can only say "this far from the link". Each extra ESP32 receiver
adds a differently oriented ellipse; their intersection pins the person down.

Model (product of experts):

    logit(cell) = sum over links l of  f( CSI features of link l , geometry of cell w.r.t. link l )
    P(cell)     = softmax over free cells of logit(cell)

``f`` is one network shared by every link and every room. A cell's geometry w.r.t. a link
is: where it lies along/across the Tx-Rx line, its excess path length and Fresnel-zone
index, its clearance from walls and obstacles, and whether an obstacle shadows the
cell-Tx or cell-Rx line. Obstacle cells (from the SLAM map) are masked out. Because the
per-link scores are summed, the same checkpoint works with 1, 2, ... K receivers; training
draws a random subset of the available links for every batch.

Training uses Room A (single link) and the procedural source rooms (4 links), human and
human + robot periods, each walk also played backwards. Layout seeds 6, 12, 18, 24 are held
out for early stopping. Rooms B, C and datasets/robot_test/heldout_rooms are never loaded.

At deployment supply the floor size, the Tx position, the receiver positions, optional
obstacle rectangles and an empty-room CSI capture for every receiver.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from models.transfer_room_localizer import (
    BLOCK, BLOCKS, CELL_M, CONTEXT, FloorGrid, GridTracker, HOP, empty_reference, error_summary,
)

ROOT_DATA = Path("datasets/robot_test")
DEFAULT_OUT = Path("slam_out/domain_localizer.pt")
KIND = "anchor_cell_scorer_multilink_v3"
WAVELENGTH_M = 3e8 / 2.4e9
SIGNAL_DIM = 4 * BLOCKS + 3 * 4
CELL_DIM = 13


# --------------------------------------------------------------------------- features
def signal_features(histories, reference):
    """One link. Per 0.25 s block: pooled magnitude of change; per subcarrier band: shadowing and motion."""
    h = np.asarray(histories, dtype=np.float64)[:, -CONTEXT:]
    blocks = h.reshape(len(h), BLOCKS, BLOCK, -1).mean(axis=2)
    spectra = np.log(np.clip(blocks / reference, 0.05, 20.0))                 # [N, 8, 52]
    change = np.diff(spectra, axis=1, prepend=spectra[:, :1])
    pooled = [np.abs(spectra).mean(2), np.sqrt(np.mean(spectra ** 2, axis=2)), spectra.std(2), np.abs(change).mean(2)]
    bands = spectra.reshape(len(h), BLOCKS, 4, 13).mean(3)                    # [N, 8, 4]
    # A body on the direct path lowers the amplitude (shadowing); off-path motion mainly adds variance.
    per_band = [bands.mean(1), bands.min(1), bands.std(1)]
    return np.concatenate(pooled + per_band, axis=1).astype(np.float32)


def link_features(histories, references):
    """histories [N, T, K, 52], references [K, 52] -> [N, K, SIGNAL_DIM]."""
    histories = np.asarray(histories)
    return np.stack([signal_features(histories[:, :, k], references[k]) for k in range(len(references))], axis=1)


def _segment_hits_box(a, b, centre, size, samples=24):
    t = np.linspace(0.05, 0.95, samples)
    pts = a[:, None] + (b - a)[:, None] * t[None, :, None]                   # [cells, samples, 2]
    return np.all(np.abs(pts - centre) <= np.asarray(size) / 2, axis=2).any(axis=1)


def make_grid(room, cell=CELL_M):
    grid = FloorGrid(room, cell)
    axes = []
    for size in grid.room:      # include fractional cells at the upper room boundaries
        left = np.arange(0, size - 1e-9, cell)
        axes.append((left + np.minimum(left + cell, size)) * 0.5)
    grid.shape = tuple(map(len, axes))
    grid.cells = np.column_stack([np.repeat(axes[0], grid.shape[1]), np.tile(axes[1], grid.shape[0])])
    return grid


def floor_features(geometry, obstacles):
    """Cell geometry relative to one link. geometry rows: Tx xy, Rx xy, room size."""
    tx, rx, room = np.asarray(geometry, dtype=float)[:3, :2]
    length = np.linalg.norm(rx - tx)
    if not np.isfinite([tx, rx, room]).all() or length < 1e-4 or np.any(room <= 0):
        raise ValueError("Supply finite room dimensions and distinct Tx/Rx coordinates")
    grid = make_grid(room)
    cells = grid.cells
    delta = cells - tx
    unit = (rx - tx) / length
    along = delta @ unit / length
    across_m = np.abs(delta @ np.array([-unit[1], unit[0]]))
    d_tx, d_rx = np.linalg.norm(delta, axis=1), np.linalg.norm(cells - rx, axis=1)
    excess_m = d_tx + d_rx - length
    wall = np.minimum(cells, room - cells).min(axis=1)
    free = np.ones(len(cells), dtype=bool)
    obstacle_gap = np.full(len(cells), 5.0)
    blocked_tx = np.zeros(len(cells), dtype=bool)
    blocked_rx = np.zeros(len(cells), dtype=bool)
    for centre, size in obstacles:
        centre, size = np.asarray(centre, float)[:2], np.asarray(size, float)[:2]
        gap = np.linalg.norm(np.maximum(np.abs(cells - centre) - size / 2, 0), axis=1)
        obstacle_gap = np.minimum(obstacle_gap, gap)
        free &= gap > 0
        blocked_tx |= _segment_hits_box(cells, np.broadcast_to(tx, cells.shape), centre, size)
        blocked_rx |= _segment_hits_box(cells, np.broadcast_to(rx, cells.shape), centre, size)
    if not free.any():
        raise ValueError("Obstacles cover every candidate cell")
    features = np.column_stack([
        along, across_m / length, d_tx / length, d_rx / length, excess_m / length, wall / length,
        across_m / 3.0, np.sqrt(excess_m / WAVELENGTH_M) / 6.0, np.log1p(excess_m), np.minimum(wall, 3.0) / 3.0,
        np.minimum(obstacle_gap, 3.0) / 3.0, blocked_tx, blocked_rx,
    ]).astype(np.float32)
    return grid, torch.from_numpy(features), torch.from_numpy(free)


def room_cells(tx, receivers, room, obstacles):
    """Grid, per-link cell features [K, C, CELL_DIM] and the free-cell mask."""
    per_link = [floor_features(np.stack([tx[:2], r[:2], room[:2]]), obstacles) for r in receivers]
    grid, _, free = per_link[0]
    return grid, torch.stack([c for _, c, _ in per_link]), free


# --------------------------------------------------------------------------- network
class CellScorer(nn.Module):
    """f(link CSI features, cell geometry w.r.t. that link) -> score. Shared by all links and rooms."""

    def __init__(self, width=64):
        super().__init__()
        self.signal = nn.Sequential(nn.Linear(SIGNAL_DIM, width), nn.ReLU(), nn.Linear(width, width))
        self.cell = nn.Sequential(nn.Linear(CELL_DIM, width), nn.Tanh(), nn.Linear(width, width))
        self.joint = nn.Sequential(nn.Linear(3 * width, width), nn.ReLU(), nn.Linear(width, 1))

    def link_scores(self, x, cells, cell_embedding=None):
        s = self.signal(x)                                                    # [N, W]
        c = self.cell(cells) if cell_embedding is None else cell_embedding    # [C, W]
        n, m = len(s), len(c)
        s_, c_ = s[:, None].expand(n, m, -1), c[None].expand(n, m, -1)
        return self.joint(torch.cat([s_, c_, s_ * c_], dim=2)).squeeze(2) + s @ c.T / s.shape[1] ** 0.5

    def forward(self, x, cells, links=None):
        """x [N, K, F], cells [K, C, D] -> summed logits [N, C] over the chosen links."""
        links = range(x.shape[1]) if links is None else links
        return sum(self.link_scores(x[:, k], cells[k]) for k in links)


class DomainLocalizer:
    """Deployment wrapper: per-link empty references, cell features and the grid tracker."""

    def __init__(self, checkpoint, empty_links, tx, receivers, room, obstacles=()):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state.get("kind") != KIND:
            raise ValueError(f"{checkpoint} is not a {KIND} checkpoint; retrain with models.domain_localizer")
        self.net = CellScorer(int(state["width"])).eval()
        self.net.load_state_dict(state["weights"])
        self.mean, self.scale = state["mean"], state["scale"]
        self.train_files = state["train_files"]
        self.train_geometries = state["train_geometries"].numpy()
        empty_links = np.asarray(empty_links, dtype=np.float32)
        if empty_links.ndim == 2:
            empty_links = empty_links[:, None]
        self.receivers = np.asarray(receivers, float).reshape(-1, np.asarray(receivers).shape[-1])[:, :2]
        if empty_links.shape[1] != len(self.receivers):
            raise ValueError("Need one empty-room capture per receiver")
        self.geometry = np.stack([np.asarray(tx, float)[:2], self.receivers[0], np.asarray(room, float)[:2]])
        self.grid, cells, self.free = room_cells(np.asarray(tx, float), self.receivers, np.asarray(room, float), obstacles)
        self.references = np.stack([empty_reference(empty_links[:, k]) for k in range(empty_links.shape[1])])
        with torch.no_grad():
            self.cell_embeddings = [self.net.cell(cells[k]) for k in range(len(cells))]
        # Tracker settings tuned on held-out source rooms (see ``tune_tracker``).
        self.power = float(state.get("tracker_power", 1.0))
        self.tracker = GridTracker(self.grid, self.free.numpy().astype(float),
                                   float(state.get("tracker_motion_sigma", 0.35)))

    @property
    def links(self):
        return len(self.references)

    @torch.no_grad()
    def heatmaps(self, histories):
        """histories [N, T, K, 52] (or [N, T, 52] for one link) -> cell probabilities [N, C]."""
        histories = np.asarray(histories)
        if histories.ndim == 3:
            histories = histories[:, :, None]
        x = torch.from_numpy(link_features(histories, self.references))
        x = ((x - self.mean) / self.scale).clamp(-5, 5)
        logits = sum(self.net.link_scores(x[:, k], None, self.cell_embeddings[k]) for k in range(self.links))
        return logits.masked_fill(~self.free, -torch.inf).softmax(dim=1).numpy()

    def track(self, history, presence=1.0):
        """Fold one frame into the Bayes filter. ``power`` < 1 tempers over-confident single-frame maps."""
        heatmap = self.heatmaps(np.asarray(history)[None])[0] ** self.power
        return self.tracker.update(heatmap / heatmap.sum(), presence)

    def reset(self):
        self.tracker.reset()


# --------------------------------------------------------------------------- data
def obstacles_of(data):
    if "obstacle_xy" in data.files:
        return list(zip(data["obstacle_xy"].reshape(-1, 2), data["obstacle_size"].reshape(-1, 2)))
    if "partition_xy" in data.files:
        return [(data["partition_xy"][:2], data["partition_size"][:2])]
    return []


def load_links(path, max_links=None):
    """CSI amplitude for every receiver [T, K, 52] plus geometry; old files give one link."""
    with np.load(path, allow_pickle=False) as z:
        if "csi_links" in z.files:
            csi, rx = np.abs(z["csi_links"]).astype(np.float32), z["rx_list"][:, :2].astype(float)
        else:
            csi, rx = np.abs(z["csi_stream"][:, 0]).astype(np.float32)[:, None], z["rx"][None, :2].astype(float)
        out = dict(csi=csi[:, :max_links], rx=rx[:max_links], tx=z["tx"][:2].astype(float),
                   room=z["room"][:2].astype(float), human=z["present_t"].astype(bool),
                   xy=z["xy_t"].astype(float), calibration=int(z["calibration_packets"]),
                   obstacles=obstacles_of(z), layout=int(z["layout_seed"]) if "layout_seed" in z.files else -1)
    return out


def survey_data(path, hop=HOP):
    d = load_links(path)
    grid, cells, free = room_cells(d["tx"], d["rx"], d["room"], d["obstacles"])
    references = np.stack([empty_reference(d["csi"][:d["calibration"], k]) for k in range(d["csi"].shape[1])])
    edges = np.flatnonzero(np.diff(np.r_[0, d["human"].astype(np.int8), 0]))
    features, positions, forward, phase = [], [], [], []
    for direction in (0, 1):
        csi, xy = d["csi"].copy(), d["xy"].copy()
        if direction:                               # the same walks played backwards
            for a, b in zip(edges[::2], edges[1::2]):
                csi[a:b], xy[a:b] = d["csi"][a:b][::-1], d["xy"][a:b][::-1]
        for a, b in zip(edges[::2], edges[1::2]):
            ends = np.arange(max(a + 200, CONTEXT), b + 1, hop)
            if not len(ends):
                continue
            features.append(link_features(csi[ends[:, None] + np.arange(-CONTEXT, 0)], references))
            positions.append(xy[ends - 1])
            forward.append(np.full(len(ends), direction == 0))
            phase.append(np.full(len(ends), a))
    xy = np.concatenate(positions)
    targets = grid.gaussian(xy, sigma=0.6) * free.numpy()
    targets /= targets.sum(axis=1, keepdims=True)
    return dict(name=str(path), layout=d["layout"], geometry=np.stack([d["tx"], d["rx"][0], d["room"]]),
                grid=grid, cells=cells, free=free, x=torch.from_numpy(np.concatenate(features)), xy=xy,
                forward=np.concatenate(forward), phase=np.concatenate(phase), target=torch.from_numpy(targets.astype(np.float32)))


def evaluate(net, mean, scale, rooms, links=None):
    """Single-frame metrics on original-direction windows using the first ``links`` receivers."""
    predictions, truth, top1, top3, chance = [], [], [], [], []
    with torch.no_grad():
        for r in rooms:
            keep = torch.from_numpy(r["forward"])
            x = ((r["x"][keep] - mean) / scale).clamp(-5, 5)
            use = range(min(links or x.shape[1], x.shape[1]))
            probs = net(x, r["cells"], use).masked_fill(~r["free"], -torch.inf).softmax(1).numpy()
            xy = r["xy"][r["forward"]]
            predictions.append(probs @ r["grid"].cells)
            truth.append(xy)
            # Pool 0.5 m mass into 1 m cells, as the benchmark does.
            coarse = np.floor(r["grid"].cells / 1.0).astype(int)
            shape = coarse.max(0) + 1
            index = coarse[:, 0] * shape[1] + coarse[:, 1]
            pooled = np.zeros((len(probs), shape.prod()))
            np.add.at(pooled.T, index, probs.T)
            target = (np.minimum(np.floor(xy).astype(int), shape - 1) * [shape[1], 1]).sum(1)
            ranked = np.argsort(-pooled, axis=1)
            top1.append(ranked[:, 0] == target)
            top3.append((ranked[:, :3] == target[:, None]).any(1))
            chance.append(np.full(len(xy), 1 / len(np.unique(index[r["free"].numpy()]))))
    summary = error_summary(np.concatenate(predictions), np.concatenate(truth))
    summary.update(top1_1m=float(np.concatenate(top1).mean()), top3_1m=float(np.concatenate(top3).mean()),
                   chance_top1_1m=float(np.concatenate(chance).mean()))
    return summary


def tune_tracker(net, mean, scale, rooms, powers=(1.0, 0.7, 0.5, 0.35, 0.25), sigmas=(0.25, 0.35, 0.5)):
    """Replay each held-out walk in time order through the grid tracker; pick the setting with the
    best 1 m top-1 + top-3 on the tracked belief."""
    maps = []
    with torch.no_grad():
        for r in rooms:
            keep = torch.from_numpy(r["forward"])
            x = ((r["x"][keep] - mean) / scale).clamp(-5, 5)
            maps.append(net(x, r["cells"]).masked_fill(~r["free"], -torch.inf).softmax(1).numpy())
    results = {}
    for power in powers:
        for sigma in sigmas:
            hits1, hits3 = [], []
            for r, m in zip(rooms, maps):
                tracker = GridTracker(r["grid"], r["free"].numpy().astype(float), sigma)
                xy, phases = r["xy"][r["forward"]], r["phase"][r["forward"]]
                coarse = np.floor(r["grid"].cells).astype(int)
                shape = coarse.max(0) + 1
                index = coarse[:, 0] * shape[1] + coarse[:, 1]
                for i in range(len(m)):
                    if i == 0 or phases[i] != phases[i - 1]:
                        tracker.reset()
                    h = m[i] ** power
                    tracker.update(h / h.sum())
                    pooled = np.bincount(index, tracker.belief, minlength=shape.prod())
                    target = min(int(xy[i, 0]), shape[0] - 1) * shape[1] + min(int(xy[i, 1]), shape[1] - 1)
                    ranked = np.argsort(-pooled)
                    hits1.append(ranked[0] == target)
                    hits3.append(target in ranked[:3])
            results[(power, sigma)] = (float(np.mean(hits1)), float(np.mean(hits3)))
    best = max(results, key=lambda k: sum(results[k]))
    return best, {f"power={k[0]}, sigma={k[1]}": dict(top1_1m=v[0], top3_1m=v[1]) for k, v in results.items()}


def fit(rooms, valid, epochs, seed, width=64):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = CellScorer(width)
    features = torch.cat([r["x"].reshape(-1, SIGNAL_DIM) for r in rooms])
    mean, scale = features.mean(0), features.std(0).clamp_min(0.004)
    optimizer = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    best = (-np.inf, None, 0)
    for epoch in range(epochs):
        net.train()
        batches = []
        for i, room in enumerate(rooms):
            order = torch.randperm(len(room["x"]))
            batches.extend((i, ids) for ids in order.split(48))
        rng.shuffle(batches)
        for i, ids in batches:
            room = rooms[i]
            k = room["x"].shape[1]
            # Random subset of receivers: the model must work with 1..K links.
            links = rng.choice(k, size=rng.integers(1, k + 1), replace=False)
            x = ((room["x"][ids] - mean) / scale).clamp(-5, 5)
            logits = net(x + 0.15 * torch.randn_like(x), room["cells"], links)[:, room["free"]]
            loss = -(logits.log_softmax(dim=1) * room["target"][ids][:, room["free"]]).sum(dim=1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
        if valid:
            net.eval()
            m = evaluate(net, mean, scale, valid)
            score = m["top3_1m"] + m["top1_1m"] - 0.1 * m["median_m"]
            if score > best[0]:
                best = (score, {k: v.clone() for k, v in net.state_dict().items()}, epoch + 1)
            print(f"epoch {epoch + 1}: held-out top-1 {m['top1_1m']:.1%} top-3 {m['top3_1m']:.1%} "
                  f"median {m['median_m']:.2f} m", flush=True)
    if best[1] is not None:
        net.load_state_dict(best[1])
    return net.eval(), mean, scale, best[2] or epochs


def default_paths():
    room_a = [ROOT_DATA / "transfer_development" / f"seed_{s}.npz" for s in (101, 103, 107, 109, 113)]
    return room_a + sorted((ROOT_DATA / "random_rooms").glob("layout_*.npz"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recordings", nargs="+", type=Path, help="default: Room A + random_rooms")
    parser.add_argument("--validation-layouts", nargs="*", type=int, default=[6, 12, 18, 24])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    paths = args.recordings or default_paths()
    if any(t in Path(p).as_posix() for p in paths for t in ("new_room", "room_c", "heldout_rooms")):
        parser.error("Unseen-room test recordings must not be used for training")
    torch.set_num_threads(4)
    print(f"Loading {len(paths)} source recordings", flush=True)
    surveys = [survey_data(p) for p in paths]
    valid = [r for r in surveys if r["layout"] in set(args.validation_layouts)]
    train = [r for r in surveys if r["layout"] not in set(args.validation_layouts)]
    if not valid or len({tuple(np.ravel(r["geometry"])) for r in train}) < 2:
        parser.error("Need held-out validation layouts and at least two distinct training rooms")
    net, mean, scale, best_epoch = fit(train, valid, args.epochs, args.seed)
    links = max(r["x"].shape[1] for r in valid)
    report = dict(validation_rooms=[r["name"] for r in valid], best_epoch=best_epoch,
                  held_out_source_rooms={f"{k}_links": evaluate(net, mean, scale, valid, k)
                                         for k in sorted({1, 2, links})},
                  training_rooms=evaluate(net, mean, scale, train))
    (power, sigma), tracking = tune_tracker(net, mean, scale, valid)
    report["tracked_held_out_source_rooms"] = tracking
    report["tracker"] = dict(power=power, motion_sigma_m=sigma)
    print(json.dumps(report["held_out_source_rooms"], indent=1), flush=True)
    print(f"Tracker: heatmap power {power}, motion sigma {sigma} m -> tracked "
          f"top-1 {tracking[f'power={power}, sigma={sigma}']['top1_1m']:.1%}, "
          f"top-3 {tracking[f'power={power}, sigma={sigma}']['top3_1m']:.1%}", flush=True)
    geometries = np.unique(np.stack([r["geometry"] for r in train]), axis=0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(kind=KIND, weights=net.state_dict(), mean=mean, scale=scale, width=64,
                    train_files=[r["name"] for r in train], train_geometries=torch.from_numpy(geometries),
                    seed=args.seed, epochs=args.epochs, best_epoch=best_epoch,
                    tracker_power=power, tracker_motion_sigma=sigma), args.out)
    report_path = args.out.with_suffix(".dev.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.out} and {report_path}", flush=True)


if __name__ == "__main__":
    main()

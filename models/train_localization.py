"""Train the CSI + LiDAR human localization model on simulated scenes."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader

from models.fusion_models import LocalizationNet, compute_loss
from simulation.sim_dataset import AreaPool, SceneConfig, SimHumanDataset, demo_pool


def _run_epoch(model, loader, device, optimizer=None) -> Dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals = {"loss": 0.0, "heat": 0.0, "state": 0.0}
    count = 0

    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            heat_logits, state_logits = model(batch["map_in"], batch["geom"], batch["csi"])
            loss, parts = compute_loss(heat_logits, state_logits, batch)
            if training:
                loss.backward()
                optimizer.step()

        size = batch["map_in"].shape[0]
        totals["loss"] += loss.detach().item() * size
        totals["heat"] += parts["heat"] * size
        totals["state"] += parts["state"] * size
        count += size

    if count == 0:
        raise ValueError("dataset produced no samples")
    return {key: value / count for key, value in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", type=Path, help="directory of AreaMap .npz files; defaults to the built-in demo map")
    parser.add_argument("--output", type=Path, default=Path("models/human_localization.pt"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--samples-per-epoch", type=int, default=128)
    parser.add_argument("--validation-samples", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--grid", type=int, default=100)
    parser.add_argument("--crop-m", type=float, default=20.0)
    args = parser.parse_args()

    if args.epochs <= 0 or args.samples_per_epoch <= 0 or args.validation_samples <= 0:
        parser.error("epochs, samples-per-epoch, and validation-samples must be positive")
    if args.batch_size <= 0 or args.grid <= 0 or args.crop_m <= 0:
        parser.error("batch-size, grid, and crop-m must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pool = AreaPool.from_dir(str(args.maps)) if args.maps else demo_pool()
    scene_cfg = SceneConfig(crop_m=args.crop_m, grid=args.grid)
    model = LocalizationNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    validation = SimHumanDataset(pool, args.validation_samples, seed=args.seed + 1, cfg=scene_cfg)
    validation_loader = DataLoader(validation, batch_size=args.batch_size, shuffle=False)

    for epoch in range(args.epochs):
        train_data = SimHumanDataset(pool, args.samples_per_epoch, seed=args.seed + epoch + 2, cfg=scene_cfg)
        train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
        train_metrics = _run_epoch(model, train_loader, device, optimizer)
        val_metrics = _run_epoch(model, validation_loader, device)
        print(
            f"epoch {epoch + 1}/{args.epochs} "
            f"train loss={train_metrics['loss']:.4f} "
            f"val loss={val_metrics['loss']:.4f} "
            f"val heat={val_metrics['heat']:.4f} "
            f"val state={val_metrics['state']:.4f}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.cpu().state_dict(),
            "model_config": {"grid": args.grid, "crop_m": args.crop_m},
            "seed": args.seed,
        },
        args.output,
    )
    print(f"saved checkpoint: {args.output}")


if __name__ == "__main__":
    main()

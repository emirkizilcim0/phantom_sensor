"""Robot-survey calibration (optional calibration step 2): adapt the detector to one room using the
robot's own setup drive, with no person present.

During setup the robot drives around the empty room (it does this anyway while LiDAR builds the
map) and the ESP32 receivers record CSI. Every window of that drive is labelled for free: no
person (the room was verified empty) and the robot's exact pose from SLAM. Those windows teach
the detector what *this* room's links look like when only the robot moves, which is where the
zero-shot detector still makes mistakes (the robot passing close to one particular link).

    # once per setup: build the room-specific detector from the survey capture
    python -m models.robot_survey_calibration --survey datasets/robot_test/robot_surveys/room_c_survey.npz --out calibration/room_c_detector.pt

    # the benchmark / viewer do the same on the fly with pipeline "pose_erm_survey"
    python -m simulation.robot_testing.evaluate_unseen_rooms --gui --pipeline pose_erm_survey --data datasets/robot_test/room_c/test_seed_317.npz

Method: only the pooled latent layer and the output layer of each ensemble member are updated
(per-link encoders frozen), lr 3e-4, 8 epochs, on the survey windows (labels empty / robot-only)
mixed 1:2 with a stored rehearsal set of labelled source-room windows in which human examples
weigh 4x. These settings were the strongest that kept human recall on the validation rooms at or
above the uncalibrated value (97.5 % vs 97.2 %); on the unseen test rooms they cut robot-only
false alarms of the detector from 11.0 % to 3.0 % at 98.5 % (from 99.0 %) human recall.
Stronger settings removed all robot false alarms but cost 2-3 points of human recall.

The survey capture must start with 8 s of empty room (its own reference); the motion check of
models.room_calibration is applied to it. Recalibrate when receivers move.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from models import domain_presence as dp
from models.room_calibration import MOTION_LIMIT, calibration_motion

DEFAULT_DETECTOR = Path("slam_out/domain_presence_pose_erm.pt")
REHEARSAL = Path("slam_out/domain_presence_pose_rehearsal.npz")
CACHE_DIR = Path("slam_out/room_calibrated")
SETTINGS = dict(lr=3e-4, epochs=8, human_weight=4.0, per_class=1500, batch=32, rehearsal_batch=64)


def build_rehearsal(checkpoint=DEFAULT_DETECTOR, out=REHEARSAL, per_class=SETTINGS["per_class"], seed=0):
    """Stratified sample of the labelled *source-room* training windows the detector was trained on."""
    c = torch.load(checkpoint, weights_only=True, map_location="cpu")
    paths = [Path(p) for p in c["train_files"] if str(p).endswith(".npz")]
    if not paths:
        raise ValueError("The checkpoint lists no simulated training recordings")
    x, m, y, _ = dp.pack([(*dp.sim_rows(p, bool(c.get("robot_pose")))[:2], 0, "") for p in paths])
    rng = np.random.default_rng(seed)
    keep = np.concatenate([rng.choice(np.flatnonzero(y.numpy() == k), min(per_class, int((y == k).sum())), replace=False)
                           for k in range(len(dp.CLASSES))])
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, x=x[keep].numpy(), mask=m[keep].numpy(), y=y[keep].numpy(), source=str(checkpoint))
    return out


def load_rehearsal(path=REHEARSAL, checkpoint=DEFAULT_DETECTOR):
    if not Path(path).is_file():
        print(f"Building rehearsal set {path} from the detector's training recordings (one time)", flush=True)
        build_rehearsal(checkpoint, Path(path))
    with np.load(path) as z:
        return torch.from_numpy(z["x"]), torch.from_numpy(z["mask"]), torch.from_numpy(z["y"]).long()


def survey_windows(survey_path, robot_pose=True):
    """Labelled windows of the survey drive (0 empty, 2 robot only), with the survey's own empty reference."""
    with np.load(survey_path, allow_pickle=False) as z:
        if z["present_t"].any():
            raise ValueError(f"{survey_path}: a robot survey must not contain a person")
        links = np.abs(z["csi_links"]) if "csi_links" in z.files else np.abs(z["csi_stream"][:, 0])[:, None]
        motion = calibration_motion(links[:int(z["calibration_packets"])])
    if motion > MOTION_LIMIT:
        raise ValueError(f"{survey_path}: motion during the survey's empty prefix (ratio {motion:.2f})")
    x, y, _ = dp.sim_rows(survey_path, robot_pose)
    return x, y


def adapt_config(config, survey_path, rehearsal, seed=0, **overrides):
    """Return a copy of a detector checkpoint adapted to the surveyed room."""
    s = {**SETTINGS, **overrides}
    x, y = survey_windows(survey_path, bool(config.get("robot_pose")))
    sx, sm, sy, _ = dp.pack([(x, y, 0, "")])
    sx = dp.standardize(sx, sm, config["mean"], config["scale"])
    rx, rm, ry = rehearsal
    rx = dp.standardize(rx, rm, config["mean"], config["scale"])
    weights = torch.ones(len(dp.CLASSES))
    weights[1] = s["human_weight"]
    states = []
    for i, state in enumerate(config["networks"]):
        torch.manual_seed(seed + i)
        g = torch.Generator().manual_seed(seed + i)
        net = dp.Detector(int(config["inputs"]), int(config["domains"]))
        net.load_state_dict(state)
        params = [p for name, p in net.named_parameters() if not name.startswith("phi")]   # per-link encoder frozen
        optimizer = torch.optim.AdamW(params, lr=s["lr"], weight_decay=0.0)
        for _ in range(s["epochs"]):
            net.train()
            for ids in torch.randperm(len(sx)).split(s["batch"]):
                rid = torch.randint(len(rx), (s["rehearsal_batch"],), generator=g)
                bx = torch.cat([sx[ids], rx[rid]])
                bm = torch.cat([sm[ids], dp.drop_links(rm[rid], g)])
                by = torch.cat([sy[ids], ry[rid]])
                loss = F.cross_entropy(net.task(net.encoder(bx + 0.08 * torch.randn_like(bx), bm)), by,
                                       weight=weights, label_smoothing=0.05)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        states.append({k: v.detach().clone() for k, v in net.eval().state_dict().items()})
    adapted = copy.copy(config)
    adapted["networks"] = states
    adapted["robot_survey"] = str(survey_path)
    adapted["robot_survey_settings"] = s
    adapted["robot_survey_windows"] = dict(empty=int((y == 0).sum()), robot=int((y == 2).sum()))
    return adapted


def calibrated_checkpoint(detector, survey, out=None, rehearsal_path=REHEARSAL):
    """Path of the room-adapted detector, computing and caching it when needed."""
    detector, survey = Path(detector), Path(survey)
    out = Path(out) if out else CACHE_DIR / f"{survey.stem}__{detector.stem}.pt"
    if out.is_file() and out.stat().st_mtime >= max(detector.stat().st_mtime, survey.stat().st_mtime):
        return out
    config = torch.load(detector, weights_only=True, map_location="cpu")
    adapted = adapt_config(config, survey, load_rehearsal(rehearsal_path, detector))
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(adapted, out)
    return out


def survey_for(recording):
    """The robot survey rendered for a simulated test room (None when there is none)."""
    recording = Path(recording)
    base = Path("datasets/robot_test/robot_surveys")
    if recording.parent.name == "new_room":
        candidate = base / "room_b_survey.npz"
    elif recording.parent.name == "room_c":
        candidate = base / "room_c_survey.npz"
    elif recording.parent.name in ("heldout_rooms", "random_rooms") and recording.name.startswith("layout_"):
        candidate = base / f"layout_{int(recording.name.split('_')[1]):02d}_survey.npz"
    else:
        return None
    return candidate if candidate.is_file() else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--survey", type=Path, required=True, help="robot-only setup drive (8 s empty first)")
    parser.add_argument("--detector", type=Path, default=DEFAULT_DETECTOR)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rehearsal", type=Path, default=REHEARSAL)
    args = parser.parse_args()
    torch.set_num_threads(4)
    out = calibrated_checkpoint(args.detector, args.survey, args.out, args.rehearsal)
    c = torch.load(out, weights_only=True)
    print(f"Saved {out}: adapted on {c['robot_survey_windows']} survey windows; threshold {c['threshold']:.3f} (unchanged)")


if __name__ == "__main__":
    main()

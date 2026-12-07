"""The DR-SPAAM person detector, fine-tuned for smoke, fog and other harsh LiDAR conditions (7 Dec 2026).

Why: on the unseen rooms the installed detector still finds 83% of visible people in medium smoke, but only 6%
of its candidates are people (42% in clear air). Smoke returns that the scan cleaner leaves behind look like
legs. This module teaches the detector what cleaned harsh scans look like.

Data (as at run time): training missions in random harsh conditions and in clear air; every scan is simulated
exactly as in the LiDAR builds (models/multi_frames.py: raycast + condition), cleaned by the installed scan
cleaner with the two scans before it, and labelled per beam: 1 = a return from a person's leg that survived the
cleaner, 0 = anything else (walls, leftover smoke, sun, ghosts). The detector starts from the installed one and
is trained on these sequences mixed with its original training data, so it keeps what it knew in clear air.
Its threshold is chosen on the validation missions; old vs new are compared on the unseen test missions in the
five test conditions.

    python -m models.detector_smoke data        # D:/kiroshi_cache/det_smoke_{train,validation,test}.npz
    python -m models.detector_smoke train       # slam_out/det_smoke/lidar_person.pt
    python -m models.detector_smoke evaluate    # slam_out/det_smoke/evaluation.json
"""
from __future__ import annotations

import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np

DATA = Path("datasets/robot_rx")
CACHE = Path("D:/kiroshi_cache")
OUT = Path("slam_out/det_smoke")
OLD_CK = Path("slam_out/lidar_person.pt")
NEW_CK = OUT / "lidar_person.pt"
CTX = 2                                    # scans before a sequence (the cleaner reads each scan with two before it)
BEAMS = 360


# --------------------------------------------------------------------------- simulation (NumPy only)
def mission_people(z):
    if "patrol_people_xy" in z.files:
        return z["patrol_people_xy"].astype(np.float32), z["patrol_people_present"].astype(bool)
    return z["patrol_human_xy"][:, None].astype(np.float32), z["patrol_human_present"][:, None].astype(bool)


def harsh_condition(name, k, clear_share):
    """Condition k of a mission for detector data (its own seeds, not the builds' ones)."""
    from simulation import lidar_conditions as lc
    rng = np.random.default_rng(zlib.crc32(f"{name}:det{k}".encode()))
    if rng.random() < clear_share:
        return {}
    while True:
        c = lc.random_condition(rng)
        if c:
            return c


def sample_job(job):
    """(name, condition, number of sequences, sequence length, seed) -> raw scans with per-beam person labels.
    Two thirds of the sequences start where someone is within 8 m of the robot."""
    name, cond, n_seq, length, seed = job
    from simulation import lidar_conditions as lc
    from simulation import s3dis_robot_mission as sim
    with np.load(DATA / f"{name}.npz") as z:
        win = sim.Window(z["occ"], z["wall"], z["floor"], float(z["res"]), z["origin"])
        pose_true, odom = z["patrol_pose"], z["patrol_odom"]
        pxy, ppr = mission_people(z)
    n, K = len(pose_true), pxy.shape[1]
    rng = np.random.default_rng(seed)
    surf = lc.Surfaces(win, cond, rng, people=K)
    vis = lc.visibility_profile(cond, n, rng)
    step = np.diff(pxy, axis=0, prepend=pxy[:1])
    heading = np.arctan2(step[..., 1], step[..., 0])
    for i in range(1, n):
        still = np.hypot(step[i, :, 0], step[i, :, 1]) < 1e-3
        heading[i, still] = heading[i - 1, still]
    phase = 2 * np.pi * np.cumsum(np.hypot(step[..., 0], step[..., 1]), 0) / 1.2
    odo_heading = np.cumsum(np.r_[0.0, np.radians(odom[1:, 1])])
    near = np.flatnonzero((ppr & (np.linalg.norm(pxy - pose_true[:, None, :2], axis=-1) < 8.0)).any(1))
    near = near[(near >= CTX) & (near < n - length)]
    total = CTX + length
    R = np.zeros((n_seq, total, BEAMS), np.float32)
    PL = np.full((n_seq, total, BEAMS), -1, np.int8)
    idx = np.zeros((n_seq, total), np.int64)
    for a in range(n_seq):
        s = int(rng.choice(near)) if len(near) and rng.random() < 2 / 3 else int(rng.integers(CTX, n - length))
        for t in range(total):
            i = s - CTX + t
            idx[a, t] = i
            bodies = []
            for j in range(K):
                if ppr[i, j]:
                    bodies += [(c, r, j) for c, r in sim.leg_circles(pxy[i, j], heading[i, j], phase[i, j])]
            r0, lab, hxy = lc.raycast(win, pose_true[i], bodies, surf, rng)
            R[a, t], _, PL[a, t] = lc.degrade(r0, lab, hxy, cond, surf, rng, vis[i])
    return dict(name=name, R=R, PL=PL, pose=pose_true[idx].astype(np.float32), head=odo_heading[idx],
                pxy=pxy[idx], ppr=ppr[idx], cond=json.dumps(cond))


def label_sequences(parts, cleaner_ck=Path("slam_out/scan_cleaner.pt")):
    """Clean every scan with the installed cleaner (two scans of context), keep the last ``length`` scans and
    label them for the detector: ranges [N,T,360] (cleaned, MAX_RANGE = no return), label [N,T,360],
    centre [N,T,360,2] (robot frame), shift [N,T] (beams), poses [N,T,3] (x, y true; heading = odometry),
    people [N][T] (robot-frame centres of people with a surviving return, within the detection range)."""
    import torch

    from models.lidar_person_detector import DETECT_RANGE, to_robot
    from models.scan_cleaner import ScanCleaner
    from models.scan_cleaner_data import align, features
    from simulation import lidar_conditions as lc
    cleaner = ScanCleaner(cleaner_ck)
    out = dict(ranges=[], label=[], centre=[], shift=[], poses=[], people=[], cond=[])
    for p in parts:
        R, PL, head = p["R"], p["PL"], p["head"]
        N, T = R.shape[:2]
        X = np.zeros((N, T - CTX, 8, BEAMS), np.float32)
        for a in range(N):
            for t in range(CTX, T):
                p1 = align(R[a, t - 1], head[a, t] - head[a, t - 1])
                p2 = align(R[a, t - 2], head[a, t] - head[a, t - 2])
                X[a, t - CTX] = features(R[a, t], p1, p2)
        with torch.inference_mode():
            prob = torch.sigmoid(cleaner.net(torch.from_numpy(X.reshape(-1, 8, BEAMS)))).numpy().reshape(N, T - CTX, BEAMS)
        raw = R[:, CTX:]
        removed = (prob >= cleaner.threshold) & (raw < lc.MAX_RANGE)
        rc = np.where(removed, lc.MAX_RANGE, raw).astype(np.float32)
        plab = PL[:, CTX:]
        lab = ((plab >= 0) & ~removed & (rc < DETECT_RANGE)).astype(np.int8)
        cen = np.zeros((N, T - CTX, BEAMS, 2), np.float32)
        people = []
        for a in range(N):
            seq_people = []
            for t in range(T - CTX):
                pose = p["pose"][a, CTX + t]
                seen = []
                for j in np.unique(plab[a, t][lab[a, t] == 1]):
                    rel = to_robot(p["pxy"][a, CTX + t, j], pose)[0]
                    cen[a, t, (plab[a, t] == j) & (lab[a, t] == 1)] = rel
                    if np.linalg.norm(rel) < DETECT_RANGE:
                        seen.append(rel)
                seq_people.append(np.asarray(seen, np.float32).reshape(-1, 2))
            people.append(seq_people)
        h = head[:, CTX:]
        shift = np.zeros(h.shape, np.int16)
        shift[:, 1:] = np.rint(np.degrees((h[:, 1:] - h[:, :-1] + np.pi) % (2 * np.pi) - np.pi)).astype(np.int16)
        poses = np.concatenate([p["pose"][:, CTX:, :2], h[..., None]], -1)
        out["ranges"].append(rc)
        out["label"].append(lab)
        out["centre"].append(cen)
        out["shift"].append(shift)
        out["poses"].append(poses)
        out["people"] += people
        out["cond"] += [p["cond"]] * N
    return {k: (np.concatenate(v) if k not in ("people", "cond") else v) for k, v in out.items()}


def save(path, d):
    people = d["people"]
    flat = [x for seq in people for x in seq]
    counts = np.array([len(x) for x in flat])
    np.savez(path, ranges=d["ranges"], label=d["label"], centre=d["centre"], shift=d["shift"], poses=d["poses"],
             people_xy=np.concatenate(flat) if len(flat) and counts.sum() else np.zeros((0, 2), np.float32),
             people_n=counts, seq_len=np.array([len(s) for s in people]), cond=np.array(d["cond"]))


def load(path):
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    xy, counts, lens = d.pop("people_xy"), d.pop("people_n"), d.pop("seq_len")
    flat, k = [], 0
    for c in counts:
        flat.append(xy[k:k + c]); k += c
    people, k = [], 0
    for L in lens:
        people.append(flat[k:k + L]); k += L
    d["people"] = people
    return d


def make_data(args):
    from multiprocessing import Pool

    from simulation import lidar_conditions as lc
    names = _names()
    plans = {
        "train": [(n, harsh_condition(n, k, 0.3 if k == 0 else 0.0), args.train_seq, 5, zlib.crc32(f"{n}:dt{k}".encode()))
                  for n in names["train"] for k in range(3)],
        "validation": [(n, harsh_condition(n, k, 0.3 if k == 0 else 0.0), 30, 12, zlib.crc32(f"{n}:dv{k}".encode()))
                       for n in names["validation"] for k in range(3)],
        "test": [(n, c, args.test_seq, 12, zlib.crc32(f"{n}:te:{cn}".encode()))
                 for n in names["test"] for cn, c in lc.TEST_CONDITIONS.items()],
    }
    t0 = time.time()
    for role, jobs in plans.items():
        out = CACHE / f"det_smoke_{role}.npz"
        if out.is_file():
            print(f"{role}: exists", flush=True)
            continue
        parts = []
        with Pool(args.procs, maxtasksperchild=8) as pool:
            for k, part in enumerate(pool.imap_unordered(sample_job, jobs)):
                parts.append(part)
                if k % 25 == 0:
                    print(f"  {role}: {k + 1}/{len(jobs)} jobs ({time.time() - t0:.0f} s)", flush=True)
        d = label_sequences(parts)
        if role == "test":                                     # keep the test condition name per sequence
            cond_names = {json.dumps(c): cn for cn, c in lc.TEST_CONDITIONS.items()}
            d["cond"] = [cond_names[c] for c in d["cond"]]
        save(out, d)
        lab = d["label"]
        print(f"{role}: {len(lab)} sequences x {lab.shape[1]} scans, person beams {lab.mean():.3%} "
              f"({time.time() - t0:.0f} s)", flush=True)


def _names():
    from models.tracking_common_names import PROCEDURAL2, TEST, TRAIN, UNSEEN, VALIDATION
    jobs = json.loads(Path("slam_out/multi_missions.json").read_text())
    have = lambda ns: [n for n in ns if (DATA / f"{n}.npz").is_file()]
    # the same missions as the system's training / validation / test builds (models/multi_frames.names_of)
    return dict(train=have(TRAIN + PROCEDURAL2 + [j["name"] for j in jobs if j["role"] == "train"]),
                validation=have(VALIDATION + [j["name"] for j in jobs if j["role"] == "validation"]),
                test=have(TEST + UNSEEN + [j["name"] for j in jobs if j["role"].startswith("test")]))


# --------------------------------------------------------------------------- training
class Seqs:
    """Adapter for models.lidar_person_detector.run_sequences."""

    def __init__(self, d, keep=None):
        keep = np.arange(len(d["ranges"])) if keep is None else keep
        self.ranges = [d["ranges"][i] for i in keep]
        self.poses = [d["poses"][i] for i in keep]
        self.people = [d["people"][i] for i in keep]


def train(args):
    import torch
    from torch import nn

    from models import lidar_person_detector as dp
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    t0 = time.time()
    new = load(CACHE / "det_smoke_train.npz")
    old_cache = sorted(Path("slam_out/feature_cache").glob("lidar_train_*.npz"))
    sets = [(new["ranges"], new["label"], new["centre"], new["shift"].astype(np.int64))]
    if old_cache:
        with np.load(old_cache[0]) as c:
            sets.append((c["ranges"], c["label"], c["centre"], c["shift"].astype(np.int64)))
    print(f"training data: {len(sets[0][0])} harsh/clear cleaned sequences + "
          f"{len(sets[1][0]) if len(sets) > 1 else 0} original ({time.time() - t0:.0f} s)", flush=True)
    offsets = [dp.targets(r, c) for r, _, c, _ in sets]
    has_person = [np.flatnonzero((lab[:, -1] == 1).any(-1)) for _, lab, _, _ in sets]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = torch.load(OLD_CK, map_location="cpu", weights_only=True)
    net = dp.DrSpaam(tuple(cfg["width"]))
    net.load_state_dict(cfg["weights"])
    net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.1)
    crop, core = 96, 64
    sl = slice((crop - core) // 2, (crop + core) // 2)
    for step in range(args.steps):
        s = 0 if (len(sets) == 1 or rng.random() < args.new_share) else 1
        ranges, label, _, shift = sets[s]
        hp = has_person[s]
        ids = np.where(rng.random(args.batch) < 0.6, rng.choice(hp, args.batch), rng.integers(len(ranges), size=args.batch))
        centre_beam = np.array([rng.choice(np.flatnonzero(label[i, -1] == 1)) + rng.integers(-20, 21)
                                if (label[i, -1] == 1).any() else rng.integers(BEAMS) for i in ids])
        beams = (centre_beam[:, None] - crop // 2 + np.arange(crop)) % BEAMS
        cut = np.stack([dp.cutouts(ranges[i], beams[k]) for k, i in enumerate(ids)])
        lab = np.take_along_axis(label[ids], beams[:, None, :], 2)
        off = np.take_along_axis(offsets[s][ids], beams[:, None, :, None], 2)
        net.train()
        logits, pred = net(torch.from_numpy(cut).to(device), torch.from_numpy(shift[ids]).to(device))
        lab_t = torch.from_numpy(lab[:, :, sl].astype(np.float32)).to(device)
        valid = lab_t >= 0
        cls = nn.functional.binary_cross_entropy_with_logits(logits[:, :, sl][valid], lab_t[valid])
        pos = lab_t > 0.5
        reg = (nn.functional.smooth_l1_loss(pred[:, :, sl][pos], torch.from_numpy(off[:, :, sl]).to(device)[pos],
                                            beta=0.05) if pos.any() else torch.zeros((), device=device))
        opt.zero_grad()
        (cls + 2 * reg).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == args.steps - 1:
            print(f"  step {step:5d}/{args.steps} cls {cls.item():.4f} reg {reg.item():.4f} ({time.time() - t0:.0f} s)",
                  flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    state = dict(kind=dp.FORMAT, width=list(cfg["width"]), weights=net.cpu().state_dict(), threshold=0.5,
                 map_threshold=float(cfg["map_threshold"]), finetuned_from=str(OLD_CK),
                 data="cleaned scans in random harsh conditions + clear (models/detector_smoke.py)")
    torch.save(state, NEW_CK)
    # threshold on the validation missions only (most F1, scan only), as the original detector's
    val = load(CACHE / "det_smoke_validation.npz")
    frames = dp.run_sequences(dp.LidarPersonDetector(NEW_CK), Seqs(val), None)
    grid = np.round(np.arange(0.2, 0.96, 0.025), 3)
    f1 = [dp.metrics(frames, th)["f1"] for th in grid]
    state["threshold"] = float(grid[int(np.argmax(f1))])
    torch.save(state, NEW_CK)
    print(f"saved {NEW_CK}: threshold {state['threshold']} (validation F1 {max(f1):.4f}) ({time.time() - t0:.0f} s)",
          flush=True)


def evaluate(args):
    """Old vs new detector on the unseen test missions, per condition: average precision and P / R / F1 at each
    detector's own threshold (scan only)."""
    from models import lidar_person_detector as dp
    test = load(CACHE / "det_smoke_test.npz")
    conds = np.array(test["cond"])
    out = {}
    for label, ck in (("installed", OLD_CK), ("smoke-trained", NEW_CK)):
        model = dp.LidarPersonDetector(ck)
        for cn in dict.fromkeys(conds):
            frames = dp.run_sequences(model, Seqs(test, np.flatnonzero(conds == cn)), None)
            m = dp.metrics(frames, model.threshold)
            out.setdefault(cn, {})[label] = dict(ap=dp.average_precision(frames), precision=m["precision"],
                                                 recall=m["recall"], f1=m["f1"], threshold=model.threshold,
                                                 median_error_m=m["median_error_m"])
            print(f"{cn:13s} {label:13s} {json.dumps(out[cn][label])}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "evaluation.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["data", "train", "evaluate"])
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--train-seq", type=int, default=50, help="sequences per training mission and condition")
    ap.add_argument("--test-seq", type=int, default=25, help="sequences per test mission and condition")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--new-share", type=float, default=0.6, help="share of batches from the new cleaned data")
    a = ap.parse_args()
    {"data": make_data, "train": train, "evaluate": evaluate}[a.cmd](a)

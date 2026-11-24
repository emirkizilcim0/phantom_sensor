"""Supervised presence scoring for a stopped robot carrying a single Wi-Fi receiver.

Train and compare against the original fusion using complete, disjoint patrol recordings:

    python -m models.robot_link_presence

Training/threshold selection use southern Area_1 missions. The final evaluation uses
the northern window of the same building. Human positions are used only to score
the subset between the anchors, never as features or to select the threshold.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from models.domain_presence import DomainPresence
from models.room_calibration import calibration_motion
from models.train_presence_3do import SupervisedPresenceModel
from models.transfer_room_detector import PresenceFilter


ROOT = Path("datasets/robot_rx")
DEFAULT_OUT = Path("slam_out/robot_link_presence.npz")
FEATURES = ("3do_log_odds", "multiroom_log_odds", "common_motion", "selective_motion",
            "coherent_motion", "recent_common_motion", "recent_selective_motion", "recent_coherent_motion")


def link_noise(empty):
    # Median absolute successive difference is robust to an occasional contaminated packet.
    if empty.ndim != 2 or empty.shape[1] != 52 or len(empty) < 400 or not np.isfinite(empty).all():
        raise ValueError("Expected at least 400 finite amplitude packets with 52 subcarriers")
    return np.maximum(np.median(np.abs(np.diff(empty, axis=0)), axis=0), 1e-12)


def features(history, noise, p3, detector):
    x = np.asarray(history, np.float64)
    if x.shape != (400, 52):
        raise ValueError("Expected a stationary four-second amplitude window of shape (400,52)")
    values = list(logit(np.clip([p3, detector], 1e-6, 1 - 1e-6)))
    # Use within-window variations; an empty reference measured a few centimetres
    # away can give a large static amplitude offset without a person present.
    scale = np.maximum(noise, link_noise(x))
    bins = (x / scale).reshape(40, 10, 52).mean(axis=1)
    for y in (bins, bins[-10:]):
        y = y - y.mean(axis=0)
        common = y.mean(axis=1, keepdims=True)
        # Mean power and the strongest coherent mode across frequencies capture
        # disturbances that cancel in the total link amplitude.
        singular = np.linalg.svd(y, compute_uv=False)[0] / np.sqrt(y.size)
        values.extend(np.log1p([common.std(), (y - common).std(), singular]))
    return np.array(values)


class RobotLinkPresence:
    """Frozen logistic fusion. Bind the noise reference at every new sensing stop."""
    def __init__(self, checkpoint=DEFAULT_OUT):
        with np.load(checkpoint, allow_pickle=False) as data:
            if str(data["kind"]) != "stationary_link_fusion_v1" or tuple(data["features"]) != FEATURES:
                raise ValueError("Expected a stationary-link presence checkpoint")
            self.mean, self.scale = data["mean"], data["scale"]
            self.coef, self.bias = data["coef"], float(data["bias"])
            self.threshold = float(data["threshold"])
        self.noise = None

    def start_stop(self, empty_packets):
        self.noise = link_noise(np.asarray(empty_packets))

    def predict(self, history, p3, detector):
        if self.noise is None:
            raise ValueError("Call start_stop with this receiver position's empty reference")
        inputs = features(history, self.noise, p3, detector)
        return float(expit(np.clip((inputs - self.mean) / self.scale, -8, 8) @ self.coef + self.bias))


def collect(path, checkpoint_dir):
    data = {k: [] for k in ("x", "y", "old", "near", "between", "stop", "motion", "baseline_fused")}
    with np.load(path, allow_pickle=False) as z:
        empty, obs = z["empty_csi"], z["sense_csi"]
        present, xy, stops, tx = z["sense_human_present"], z["sense_human_xy"], z["stop_patrol_pose"], z["tx"][:2]
        cal_len = z.get("cal_len", np.full(len(empty), empty.shape[1]))
        sense_len = z.get("sense_len", np.full(len(obs), obs.shape[1]))
    for i, rx in enumerate(stops):
        ref = empty[i, :cal_len[i]]
        noise = link_noise(ref)
        d3 = SupervisedPresenceModel(checkpoint_dir / "3do_presence.pt", empty_packets=ref)
        dm = DomainPresence(checkpoint_dir / "domain_presence_erm.pt", ref)
        old = PresenceFilter()
        for end in range(400, int(sense_len[i]) + 1, 25):
            w = obs[i, end - 400:end]
            p3 = float(d3.predict_histories(w[None])[0][0])
            p2 = dm.predict_history(w)
            b = old.update([p3, p2], [d3.threshold, dm.threshold])
            labels = present[i, end - 400:end]
            if (labels != labels[-1]).any():
                continue
            point = xy[i, end - 1]
            axis = rx - tx
            u = (point - tx) @ axis / max(axis @ axis, 1e-12)
            distance = np.linalg.norm(point - (tx + u * axis))
            near = np.linalg.norm(point - tx) + np.linalg.norm(point - rx) - np.linalg.norm(axis) <= 1.5
            motion = calibration_motion(w)
            data["x"].append(features(w, noise, p3, p2))
            data["y"].append(bool(labels[-1]))
            data["old"].append(b >= 0.5 and motion > 1.3)
            data["near"].append(near)
            data["between"].append(0 <= u <= 1 and distance <= 1.0)
            data["stop"].append(i)
            data["motion"].append(motion)
            data["baseline_fused"].append(b)
    return {key: np.asarray(values) for key, values in data.items()}


def fit(data):
    x, y = data["x"], data["y"].astype(float)
    mean, scale = x.mean(axis=0), x.std(axis=0).clip(0.05)
    x = np.clip((x - mean) / scale, -8, 8)
    # Equal class contribution; use nonnegative coefficients to avoid learning
    # that stronger motion is evidence of an empty room.
    weights = np.where(y, 0.5 / y.sum(), 0.5 / (len(y) - y.sum()))

    def objective(params):
        scores = x @ params[:-1] + params[-1]
        cost = weights @ (np.logaddexp(0, scores) - y * scores) + 0.01 * (params[:-1] @ params[:-1])
        residual = weights * (expit(scores) - y)
        return cost, np.r_[x.T @ residual + 0.02 * params[:-1], residual.sum()]

    result = minimize(objective, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B",
                      bounds=[(0, None)] * x.shape[1] + [(None, None)])
    if not result.success:
        raise RuntimeError(result.message)
    return mean, scale, result.x[:-1], result.x[-1]


def negative_controls(path):
    """Known empty source CSI with deliberately unreliable upstream model scores.

    Pose mismatch can corrupt either raw classification score. Vary those scores
    independently over empty motion patterns so neither can trigger the head alone.
    """
    rows = []
    with np.load(path, allow_pickle=False) as recording:
        captures = recording["empty_csi"]
        lengths = recording.get("cal_len", np.full(len(captures), captures.shape[1]))
    for capture, length in zip(captures, lengths):
        ref = capture[:length]
        noise = link_noise(ref)
        for end in range(400, len(ref) + 1, 100):
            for p3 in (0.001, 0.999999):
                for detector in (0.001, 0.999999):
                    rows.append(features(ref[end - 400:end], noise, p3, detector))
    return np.asarray(rows)


def report(data, calls):
    y = data["y"]
    groups = {}
    for label,mask in (("all_human",y),("near_link_human",y&data["near"]),
                       ("between_anchors_human",y&data["between"]),("empty",~y)):
        groups[label] = dict(windows=int(mask.sum()), called_human=int(calls[mask].sum()),
                             stops=int(len(np.unique(data["stop"][mask]))),
                             rate=float(calls[mask].mean()) if mask.any() else None)
    return groups


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",type=Path,default=ROOT/"area1_mission.npz")
    parser.add_argument("--validation",type=Path,default=ROOT/"area1_mission_s2.npz")
    parser.add_argument("--test",type=Path,default=ROOT/"area1_north_s3.npz")
    parser.add_argument("--checkpoints",type=Path,default=Path("slam_out"))
    parser.add_argument("--out",type=Path,default=DEFAULT_OUT)
    args = parser.parse_args()
    if len({p.resolve() for p in (args.train,args.validation,args.test)}) != 3:
        parser.error("Supply separate training, validation and test recordings")
    torch.set_num_threads(1)
    train = collect(args.train,args.checkpoints)
    valid = collect(args.validation,args.checkpoints)
    controls = negative_controls(args.train)
    mean,scale,coef,bias = fit(dict(x=np.vstack((train["x"], controls)),
                                    y=np.r_[train["y"], np.zeros(len(controls), bool)]))
    def scores(data):
        return expit(np.clip((data["x"]-mean)/scale,-8,8) @ coef+bias)
    # Choose an operating point retaining all empty validation windows as negatives.
    empty_scores = np.r_[scores(valid)[~valid["y"]], scores(dict(x=negative_controls(args.validation)))]
    threshold = max(0.5,float(np.nextafter(empty_scores.max(),1.0)))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    np.savez(args.out,kind="stationary_link_fusion_v1",features=FEATURES,mean=mean,scale=scale,
             coef=coef,bias=bias,threshold=threshold,train=str(args.train),validation=str(args.validation))
    test = collect(args.test,args.checkpoints)
    metrics = dict(threshold=threshold, empty_training_controls=len(controls), features=dict(zip(FEATURES,coef.tolist())),
                   note="Near: path excess <=1.5m. Between: within 1m perpendicular distance inside segment. Window-end truth; only homogeneous 4s windows.")
    for name,data,path in (("train",train,args.train),("validation",valid,args.validation),("test",test,args.test)):
        metrics[name]=dict(recording=str(path),baseline=report(data,data["old"]),model=report(data,scores(data)>=threshold))
    out = args.out.with_suffix(".json")
    out.write_text(json.dumps(metrics,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(metrics["test"],indent=2))
    print(f"Saved {args.out} and {out}")


if __name__ == "__main__":
    main()

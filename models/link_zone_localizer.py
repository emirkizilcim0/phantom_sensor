"""Where around the Tx -> robot-Rx link is the person? A learned CSI likelihood over link zones.

One amplitude-only link cannot give a 2-D position on its own. It does carry one thing: a person
moving close to the link disturbs it far more than a person far from it. "Close" is measured by
the excess path, |P - Tx| + |P - Rx| - |Tx - Rx|. Points with equal excess lie on an ellipse whose
foci are the two antennas (the Fresnel-zone geometry).

The model learns P(zone | CSI) from the robot-link presence head's log-odds. The zones are
excess-path bins 0-0.5, 0.5-1.5, 1.5-3, 3-6 and over 6 m. For a map cell, the likelihood is
P(zone(cell) | CSI) / P(zone), raised to kappa = 1/16: a decision comes every 0.25 s from a 4 s
window, so 16 decisions share the same data and count as one observation. The person tracker
multiplies this into its belief, together with LiDAR's negative information and the walking model.
Each stop gives a different family of ellipses, so evidence from several stops intersects.

The information is real but weak. Measured on missions never used for fitting, it is
+0.14 to +0.18 nats per window over the zone prior. A moving person changes zone within seconds,
so the evaluation forgets old evidence (factor 0.8 per window), as the tracker's walking model does.

    python -m models.link_zone_localizer      # fit on area1_mission, check on _s2, test on north_s3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import logit, softmax

DATA = Path("datasets/robot_rx")
DEFAULT = Path("slam_out/link_zone.npz")
KIND = "link_zone_v1"
EDGES = np.array([0.5, 1.5, 3.0, 6.0])        # excess-path zone boundaries (m)
KAPPA = 25 / 400                              # hop / window: 16 overlapping decisions = one observation
FORGET = 0.8                                  # evaluation only: evidence decays per 0.25 s, the person moves


def excess_path(points, tx, rx):
    points = np.atleast_2d(points)
    return (np.linalg.norm(points - tx, axis=1) + np.linalg.norm(points - rx, axis=1)
            - np.linalg.norm(np.asarray(rx) - tx))


class LinkZoneModel:
    def __init__(self, path=DEFAULT):
        with np.load(path, allow_pickle=False) as z:
            if str(z["kind"]) != KIND:
                raise ValueError(f"{path} is not a link-zone checkpoint")
            self.coef, self.intercept = z["coef"], z["intercept"]
            self.prior, self.edges, self.kappa = z["prior"], z["edges"], float(z["kappa"])

    def zone_probs(self, score):
        s = logit(np.clip(score, 1e-4, 1 - 1e-4))
        return softmax(self.coef[:, 0] * s + self.intercept)

    def likelihood(self, score, excess):
        """Per-cell factor for one 0.25 s CSI decision (already tempered by kappa)."""
        ratio = self.zone_probs(score) / self.prior
        return ratio[np.digitize(excess, self.edges)] ** self.kappa


# --------------------------------------------------------------------------- data
def windows(path, checkpoints=Path("slam_out")):
    """Head scores of every homogeneous 4 s window with a person present, with the true excess path."""
    from models.domain_presence import DomainPresence
    from models.robot_link_presence import RobotLinkPresence
    from models.train_presence_3do import SupervisedPresenceModel

    head = RobotLinkPresence(checkpoints / "robot_link_presence.npz")
    rows = {k: [] for k in ("score", "excess", "stop")}
    with np.load(path, allow_pickle=False) as z:
        empty, obs = z["empty_csi"], z["sense_csi"]
        present, xy, stops, tx = z["sense_human_present"], z["sense_human_xy"], z["stop_patrol_pose"], z["tx"][:2]
        cal_len = z["cal_len"] if "cal_len" in z.files else np.full(len(empty), empty.shape[1])
        sense_len = z["sense_len"] if "sense_len" in z.files else np.full(len(obs), obs.shape[1])
    for i, rx in enumerate(stops):
        ref = empty[i, :cal_len[i]]
        head.start_stop(ref)
        p3m = SupervisedPresenceModel(checkpoints / "3do_presence.pt", empty_packets=ref)
        dm = DomainPresence(checkpoints / "domain_presence_erm.pt", ref)
        for end in range(400, int(sense_len[i]) + 1, 25):
            labels = present[i, end - 400:end]
            if not labels.all():
                continue
            w = obs[i, end - 400:end]
            score = head.predict(w, float(p3m.predict_histories(w[None])[0][0]), dm.predict_history(w))
            rows["score"].append(score)
            rows["excess"].append(float(excess_path(xy[i, end - 1], tx, rx)[0]))
            rows["stop"].append(i)
    return {k: np.asarray(v) for k, v in rows.items()}


def gain(model, data, kappa=None):
    """Mean log P(true zone) - log P_prior(true zone), in nats: per window alone, and accumulated over
    each stop's windows with tempering kappa and forgetting FORGET (the person keeps walking)."""
    zone = np.digitize(data["excess"], model.edges)
    probs = np.array([model.zone_probs(s) for s in data["score"]])
    per_window = float(np.mean(np.log(probs[np.arange(len(zone)), zone]) - np.log(model.prior[zone])))
    kappa = model.kappa if kappa is None else kappa
    combined = []
    for stop in np.unique(data["stop"]):
        acc = np.zeros(len(model.prior))
        for p, z in zip(probs[data["stop"] == stop], zone[data["stop"] == stop]):
            acc = FORGET * acc + kappa * (np.log(p) - np.log(model.prior))
            post = softmax(np.log(model.prior) + acc)
            combined.append(np.log(post[z]) - np.log(model.prior[z]))
    return per_window, float(np.mean(combined))


def main():
    from sklearn.linear_model import LogisticRegression

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", type=Path, default=DATA / "area1_mission.npz")
    parser.add_argument("--validation", type=Path, default=DATA / "area1_mission_s2.npz")
    parser.add_argument("--test", type=Path, default=DATA / "area1_north_s3.npz")
    parser.add_argument("--out", type=Path, default=DEFAULT)
    args = parser.parse_args()
    if len({p.resolve() for p in (args.train, args.validation, args.test)}) != 3:
        parser.error("Fitting, checking and testing need three different missions")
    import torch

    torch.set_num_threads(2)
    train, valid, test = (windows(p) for p in (args.train, args.validation, args.test))
    zone = np.digitize(train["excess"], EDGES)
    clf = LogisticRegression(C=1.0, max_iter=5000).fit(logit(np.clip(train["score"], 1e-4, 1 - 1e-4))[:, None], zone)
    if list(clf.classes_) != list(range(len(EDGES) + 1)):
        raise RuntimeError("Every zone needs training windows")
    prior = np.bincount(zone, minlength=len(EDGES) + 1) / len(zone)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, kind=KIND, coef=clf.coef_, intercept=clf.intercept_, prior=prior, edges=EDGES, kappa=KAPPA,
             train=str(args.train), validation=str(args.validation))
    model = LinkZoneModel(args.out)
    report = dict(edges_m=EDGES.tolist(), kappa=KAPPA, forgetting_in_evaluation=FORGET, train_windows=len(train["score"]),
                  zone_prior=prior.round(3).tolist(),
                  note="Information gain over the zone prior, nats; >0 means CSI narrows down where the person is.")
    for name, data in (("validation", valid), ("test", test)):
        per_window, per_stop = gain(model, data)
        z = np.digitize(data["excess"], EDGES)
        top = np.array([np.argmax(model.zone_probs(s)) for s in data["score"]])
        report[name] = dict(windows=len(z), gain_per_window_nats=round(per_window, 3),
                            gain_accumulated_over_stop_nats=round(per_stop, 3),
                            zone_accuracy=round(float(np.mean(top == z)), 3),
                            zone_accuracy_prior_only=round(float(np.mean(z == np.argmax(prior))), 3),
                            near_link_called=round(float(np.mean(top[z == 0] == 0)), 3) if (z == 0).any() else None)
    out = args.out.with_suffix(".json")
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"saved {args.out} and {out}")


if __name__ == "__main__":
    main()

"""Transfer 05 ablation V: learned physical validity of search centres (separate proposal generator).
Labels (training/validation rooms only; simulator geometry used for SUPERVISION, never at inference):
a Screen cell centre is valid at prefix k if it is on floor, has 32 cm clearance and a 0.32 m body there would be
hidden from every LiDAR scan up to the end of listen k. A small CNN maps the centred causal map to 24x24 validity
logits; proposals = T4 Screen logits + beta * log sigmoid(validity), beta chosen on validation
(maximise valid centres with three-region coverage loss <= 5 points, the T4 rule).
    python simulation/v6next/t5_valid.py labels | fit | props"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation"), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
BASE = ROOT / "slam_out/v6_next"
RUN = BASE / "transfer_05/run"
CK = BASE / "transfer_05/checkpoints"
SHIFT = np.array([2.0, 0.0])
BETAS = (0., .25, .5, 1., 2., 4.)


from t5_valid_labels import cells, labels  # noqa: E402  (torch-free label workers)


class Valid(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(4, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 32, 3, padding=1, stride=2), nn.SiLU(),
                               nn.Conv2d(32, 32, 3, padding=2, dilation=2), nn.SiLU(), nn.Conv2d(32, 32, 3, padding=1, stride=2), nn.SiLU(),
                               nn.Conv2d(32, 32, 3, padding=2, dilation=2), nn.SiLU(), nn.Conv2d(32, 1, 1))

    def forward(self, m):
        """m [B,2,96,96] centred occupied/free -> [B,576] validity logits on the Screen's 24x24 cells."""
        B = len(m)
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, 96, device=m.device), torch.linspace(-1, 1, 96, device=m.device), indexing="ij")
        z = self.f(torch.cat([m, xx.expand(B, 1, -1, -1), yy.expand(B, 1, -1, -1)], 1))   # [B,1,24,24]
        return z.flatten(1)


def views(part):
    import t5_props as TP
    from t4_floor import S
    P = dict(np.load(RUN / f"props_{part}.npz"))
    out = []
    for i, n in enumerate(P["names"]):
        maps = TP.light(n)[0]
        out.append([S.center(maps[k], P["stops"][i][min(k, 2), 0])[0] for k in range(5)])
    return np.array(out, np.float32)                                              # [R,5,2,96,96]


def fit(seed=31, steps=3000):
    torch.manual_seed(seed)
    dev = "cuda"
    Xtr, Ytr = torch.tensor(views("train")).flatten(0, 1).to(dev), torch.tensor(np.load(RUN / "valid_train.npy")).flatten(0, 1).float().to(dev)
    Xva, Yva = torch.tensor(views("val")).flatten(0, 1).to(dev), torch.tensor(np.load(RUN / "valid_val.npy")).flatten(0, 1).float().to(dev)
    # orientation check against the Screen's own cell order: the label grid uses t3_search.cells
    import t3_search
    assert np.allclose(t3_search.cells("cpu").numpy(), cells())
    net = Valid().to(dev); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    best, hist = 1e9, []
    for step in range(1, steps + 1):
        i = torch.randint(len(Xtr), (32,), device=dev)
        x, y = Xtr[i], Ytr[i].view(-1, 24, 24)
        if step % 2:                                                              # flips keep labels consistent
            x, y = x.flip(-1), y.flip(-1)
        if step % 3 == 0:
            x, y = x.flip(-2), y.flip(-2)
        loss = F.binary_cross_entropy_with_logits(net(x), y.flatten(1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 200 == 0:
            with torch.no_grad():
                vl = float(F.binary_cross_entropy_with_logits(net(Xva), Yva))
            hist.append([step, float(loss), vl])
            if vl < best:
                best = vl; torch.save(dict(state=net.state_dict(), step=step, val=vl), CK / "valid.pt")
    (CK / "valid.json").write_text(json.dumps(hist))
    print("valid best", best)


@torch.no_grad()
def props():
    """Validity-aware proposals for every part and prefix; beta chosen on validation only."""
    from t4_floor import Screen, S
    import t5_props as TP
    from t4_rooms import read
    screen = Screen(); weight = read(BASE / "transfer_04/floor_selection.json")["weight"]
    net = Valid(); net.load_state_dict(torch.load(CK / "valid.pt", weights_only=True)["state"]); net.eval()
    out = {}
    for part in ("val", "train", "test"):
        V = torch.tensor(views(part))
        R = len(V)
        base, ground = screen.encode(V.flatten(0, 1))
        lv = F.logsigmoid(net(V.flatten(0, 1)))
        z0 = torch.lerp(base, ground[:, 2], weight)
        res = {}
        for b in BETAS:
            picks = S.sequence(screen.maps, z0 + b * lv)
            idx = (picks[:, :, None] - screen.maps[0].xy).square().sum(-1).argmin(-1)
            P = dict(np.load(RUN / f"props_{part}.npz"))
            d = np.array([[[int(round(P["stops"][r][min(k, 2), 0] / .15)) * .15, 0] for k in range(5)] for r in range(R)], np.float32)
            res[b] = dict(props=picks.view(R, 5, 3, 2).numpy() + d[:, :, None], prior=(z0 + b * lv).gather(1, idx).view(R, 5, 3).numpy(), idx=idx.view(R, 5, 3).numpy())
        out[part] = res
    # beta on validation: centre validity (labels) and coverage of the validation missions' current positions
    import t5_model as TM
    v = TM.load("val", ())
    lab = np.load(RUN / "valid_val.npy")
    table = []
    for b in BETAS:
        r = out["val"][b]
        cov = (np.linalg.norm(r["props"][v["room"]] - v["y"][:, :, None], axis=-1) < 2).any(-1).mean()
        val = np.take_along_axis(lab, r["idx"].reshape(len(lab), 5, 3), -1).mean()
        table.append([b, float(cov), float(val)])
    allowed = [t for t in table if t[1] >= table[0][1] - .05]
    choice = max(allowed, key=lambda t: t[2])[0]
    for part in ("val", "train", "test"):
        r = out[part][choice]; P = dict(np.load(RUN / f"props_{part}.npz"))
        np.savez_compressed(RUN / f"props_{part}_V.npz", names=P["names"], props=r["props"], prior=r["prior"], idx=r["idx"],
                            stops=P["stops"], tx=P["tx"], t_end=P["t_end"])
    assert np.allclose(out["val"][0.]["props"], dict(np.load(RUN / "props_val.npz"))["props"], atol=1e-5)
    (BASE / "transfer_05/valid_selection.json").write_text(json.dumps(dict(table=table, beta=choice, rule="max validity with coverage loss <= 5 points (validation)"), indent=1))
    print(table, "beta", choice)


if __name__ == "__main__":
    torch.set_num_threads(4)
    dict(labels=labels, fit=fit, props=props)[sys.argv[1]]()

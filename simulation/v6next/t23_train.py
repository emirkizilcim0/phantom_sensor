"""Transfer 23 training, conditions, decoding strategies and metrics (CPU).
  python -B t23_train.py fit <name> [k=v ...]     # one configuration, seeds from config
Datasets are built from t23_features caches. Labels never enter model inputs."""
import sys, json, time, math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import t23_features as tf
from t21_fit import m, t
from models.movement_fusion import MovementFusion, HEADS

OUT, BASE = tf.OUT, tf.BASE
RUNS = BASE / 'runs'
GRID = t.GRID.float()
ROUTES, MODES = ('moving', 'stay'), ('final', 'causal')


def jdump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, default=float))


# ------------------------------------------------------------------------------------------- data assembly
def sample(d, route, mode, cond='intact', partner=None, wifi_src=None):
    """One building, one route/LiDAR mode, one Wi-Fi condition -> batch of 8 walks (inputs + labels).
    Conditions swap or remove Wi-Fi *after* the frozen per-listen evidence, then re-run the frozen stack, so
    LiDAR, map, poses and timing stay identical. partner: index permutation of the 8 walks (same building)."""
    key = f'{route}_{mode}'
    z = d['z'][key]
    wifi = (wifi_src if wifi_src is not None else d['wifi'])[tf.LISTEN[route]].transpose(0, 1)       # (8,3,100,52)
    feat = z['feat'].clone(); radio = z['radio'].clone(); wifi = wifi.clone()
    geo = d['geom'][route].expand(8, -1, -1).clone()
    zz = dict(z)
    rerun = cond != 'intact'
    if cond in ('early_swap', 'final_swap', 'all_swap'):
        sl = {'early_swap': slice(0, 2), 'final_swap': slice(2, 3), 'all_swap': slice(0, 3)}[cond]
        feat[:, sl] = z['feat'][partner, sl]; radio[:, sl] = z['radio'][partner, sl]; wifi[:, sl] = wifi[partner, sl]
    elif cond == 'final_only':                       # early Wi-Fi removed, pose history collapsed to the final stop
        feat[:, :2] = 0; radio[:, :2] = 0; wifi[:, :2] = wifi[:, 2:3]
        zz['tx'] = z['tx'][:, -1:].expand_as(z['tx']).clone()
        geo[:, :2] = geo[:, 2:3]
    elif cond in ('map_only', 'geometry_only'):
        feat.zero_(); radio.zero_(); wifi = wifi.mean(2, keepdim=True).expand_as(wifi).clone()   # no dynamics
    elif cond == 'nobody':
        zn = d['z'][key + '_nobody']
        feat, radio = zn['feat'].clone(), zn['radio'].clone()
        wifi = d['nobody'][tf.LISTEN[route]].transpose(0, 1).clone()
    elif cond == 'shuffled_pose':                    # Wi-Fi intact, geometry from another walk order (partner)
        geo = geo[partner] if partner is not None else geo
    if cond in ('wifi_only', 'geometry_only'):
        zz['base'] = torch.full_like(z['base'], -math.log(576)); zz['valid'] = torch.zeros_like(z['valid'])
        zz['scan'] = torch.zeros_like(z['scan'])
    zz['feat'], zz['radio'] = feat, radio
    if rerun:
        r = tf.t19(zz)
        x36, raw19, t19ids = r['x36'], r['raw19'].transpose(0, 1), r['T19']
        extra = dict(T21=r['T21'], T14map=r['T14map'])
    else:
        r = d['t19'][key]
        x36, raw19, t19ids = r['x36'], r['raw19'].transpose(0, 1), r['T19']
        extra = dict(T21=r['T21'], T14map=r['T14map'])
    if cond == 'geometry_only':
        x36 = torch.zeros_like(x36)
    return dict(x36=x36.half(), raw19=raw19.half(), wifi=wifi.half(), feat=feat.float(), geo=geo.float(),
                y=d['labels'][route][:, -1].clone(), ok=d['ok'].expand(8, -1).clone(), conn=d['connected'].expand(8, -1).clone(),
                T19=t19ids.clone(), **{k: v.clone() for k, v in extra.items()})


def partner_of(d):
    """Matched buildings: the endpoint partner (pairs 2i, 2i+1). Ordinary: another walk in the building."""
    j = torch.arange(8)
    return j ^ 1 if d['kind'] == 'matched' else j.roll(2)


def collate(parts):
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def dataset(split, combos=(('moving', 'final'), ('stay', 'final'), ('moving', 'causal'), ('stay', 'causal')), cond='intact'):
    blds = tf.load_split(split)
    parts, meta = [], []
    for b, d in enumerate(blds):
        for route, mode in combos:
            parts.append(sample(d, route, mode, cond))
            meta += [(b, j, route, mode, d['kind']) for j in range(8)]
    data = collate(parts)
    data['bld'] = torch.tensor([x[0] for x in meta]); data['walk'] = torch.tensor([x[1] for x in meta])
    data['route'] = torch.tensor([ROUTES.index(x[2]) for x in meta]); data['mode'] = torch.tensor([MODES.index(x[3]) for x in meta])
    data['matched'] = torch.tensor([x[4] == 'matched' for x in meta])
    return data, blds


# ------------------------------------------------------------------------------------------- augmentation
def augment(b, rng):
    """D4 symmetry applied identically to every grid map, every 2-vector (geometry, targets) and heading."""
    fx, fy, tr = rng.random() < .5, rng.random() < .5, rng.random() < .5
    if not (fx or fy or tr):
        return b
    b = dict(b)
    def grid(v):
        g = v.unflatten(-1, (24, 24))
        if fx: g = g.flip(-1)
        if fy: g = g.flip(-2)
        if tr: g = g.transpose(-1, -2)
        return g.flatten(-2)
    def vec(v):
        v = v.clone()
        if fx: v[..., 0] = -v[..., 0]
        if fy: v[..., 1] = -v[..., 1]
        if tr: v = v.flip(-1)
        return v
    for k in ('x36', 'raw19', 'ok', 'conn'):
        b[k] = grid(b[k])
    geo = b['geo'].clone()
    for sl in (slice(0, 2), slice(2, 4), slice(4, 6), slice(11, 13), slice(13, 15)):
        geo[..., sl] = vec(geo[..., sl])
    b['geo'] = geo
    b['y'] = vec(b['y'])
    # cell ids of T19 picks move with the grid
    idx = torch.arange(576).reshape(1, 576)
    perm = grid(idx.float()).long()[0]                       # perm[new] = old
    inv = torch.empty_like(perm); inv[perm] = torch.arange(576)
    b['T19'] = inv[b['T19']]
    return b


# ------------------------------------------------------------------------------------------- model and loss
def make(cfg, feat_dim):
    return MovementFusion(feat_dim, temporal=cfg['temporal'], film=cfg['film'])


def forward(net, b, cfg):
    wifi, feat = b['wifi'], b['feat']
    if cfg.get('inputs') == 'feat':
        wifi = torch.zeros_like(wifi)
    if cfg.get('inputs') == 'raw':
        feat = torch.zeros_like(feat)
    return net(b['x36'], b['raw19'], wifi, feat, b['geo'])


def targets(b):
    y = b['y']
    d = (GRID[None] - y[:, None]).norm(dim=-1)                                 # (B,576)
    ang = torch.atan2(GRID[None, :, 1], GRID[None, :, 0]) - torch.atan2(y[:, 1], y[:, 0])[:, None]
    opp = torch.cos(ang) < 0
    d19 = d.gather(1, b['T19'])                                                  # (B,3)
    lab = torch.stack([d < 1, d < 2, d > 4, d > 6, opp, d / 4, d + 1.0 < d19[:, :1]], 1).float()
    miss = (d19.min(1).values > 2).float()
    return d, lab, miss


def loss_fn(out, b, cfg):
    logits, heads, miss, _ = out
    d, lab, allmiss = targets(b)
    soft = (-d.square() / .62).softmax(1)
    ce = -(soft * logits.log_softmax(1)).sum(1)
    p19 = b['raw19'][:, 0].float().softmax(1)
    w = (.25 + 50 * p19).clamp(max=3.)
    w = w.scatter_add(1, b['T19'], torch.full_like(b['T19'], 2., dtype=w.dtype))
    bce = F.binary_cross_entropy_with_logits
    aux = 0
    for k, name in enumerate(HEADS):
        if name == 'err':
            aux = aux + (F.smooth_l1_loss(heads[:, k], lab[:, k], reduction='none') * w).mean(1)
        else:
            aux = aux + (bce(heads[:, k], lab[:, k], reduction='none') * w).mean(1)
    per = ce + .5 * aux + .5 * bce(miss, allmiss, reduction='none')
    obj = cfg.get('objective', 'ce')
    if obj == 'cvar':                                # extra weight on the hardest 20% of the batch
        k = max(1, int(.2 * len(per)))
        per = per + per.topk(k).values.sum() / len(per)
    elif obj == 'exp':                               # expected distance under the heatmap (collapse risk)
        per = per + .05 * (logits.softmax(1) * d).sum(1)
    return per.mean(), ce.mean()


def norm_stats(net, data):
    if net.temporal == 'none':
        return
    f = data['feat'].flatten(0, 1)
    net.listen.mu.copy_(f.mean(0)); net.listen.sd.copy_(f.std(0).clamp_min(1e-4))
    w = data['wifi'][:512].float()
    net.listen.dyn_sd.copy_((w - w.mean(2, keepdim=True)).std((0, 1, 2)).clamp_min(1e-4))
    lv = w.mean((2, 3)).flatten()
    net.listen.lvl.copy_(torch.stack([lv.mean(), lv.std().clamp_min(1e-4)]))


def batches(data, idx):
    return {k: v[idx] for k, v in data.items()}


@torch.no_grad()
def predict(net, data, cfg, bs=256):
    net.eval()
    outs = []
    for i in range(0, len(data['y']), bs):
        b = batches(data, slice(i, i + bs))
        lo, he, mi, h = forward(net, b, cfg)
        outs.append((lo, he, mi, h))
    net.train()
    return tuple(torch.cat(x) for x in zip(*outs))


def fit(cfg, train, val, seed, log=None, steps=None, labels_perm=None):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = make(cfg, train['feat'].shape[-1])
    norm_stats(net, train)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.get('lr', 2e-3), weight_decay=cfg.get('wd', .02))
    steps = steps or cfg.get('steps', 1500)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.get('lr', 2e-3), total_steps=steps, pct_start=.1)
    best, state, curve = np.inf, None, []
    n = len(train['y'])
    for i in range(1, steps + 1):
        idx = torch.randint(n, (cfg.get('bs', 64),))
        b = batches(train, idx)
        if cfg.get('augment', True):
            b = augment(b, rng)
        if labels_perm is not None:
            b['y'] = labels_perm[idx]
        loss, ce = loss_fn(forward(net, b, cfg), b, cfg)
        opt.zero_grad(set_to_none=True); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step(); sched.step()
        if i % 100 == 0 or i == steps:
            out = predict(net, val, cfg)
            vloss, vce = loss_fn(out, val, cfg)
            curve.append(dict(step=i, train=loss.item(), val=vloss.item(), val_ce=vce.item(), grad=gn.item()))
            if log: print(cfg.get('name'), seed, curve[-1], flush=True)
            if float(vloss) < best:
                best = float(vloss); state = {k: v.clone() for k, v in net.state_dict().items()}; chosen = i
    net.load_state_dict(state)
    return net, dict(best_val=best, step=chosen, curve=curve)


# ------------------------------------------------------------------------------------------- decoding
def raw23(out, data):
    logits, heads, miss, _ = out
    r19 = data['raw19'].float()
    H = {k: heads[:, i] for i, k in enumerate(HEADS)}
    return (logits, r19[:, 1], H['hit2'], H['far6'], H['opp'], H['err'] * 4 / 4)


def decode_full(out, data, cfg19):
    ids, _ = m.rank(raw23(out, data), tf.stack()['dec'], cfg19)
    return ids


def strat_reorder(out, data, lam, margin):
    _, heads, _, _ = out
    H = {k: heads[:, i].sigmoid() for i, k in enumerate(HEADS)}
    ids = data['T19']
    score = (H['hit2'] - lam * H['far6']).gather(1, ids)
    top = score.argmax(1)
    gain = score.gather(1, top[:, None])[:, 0] - score[:, 0]
    top = torch.where(gain > margin, top, 0)
    order = torch.arange(3).expand_as(ids).clone()
    order.scatter_(1, top[:, None], -1)
    return ids.gather(1, order.argsort(1))


def covered(a, b, r=2.):
    return (GRID[a][:, :, None] - GRID[b][:, None]).norm(dim=-1).min(-1).values < r


def strat_replace(out, data, full, tau):
    """Selective correction: T23's first region replaces T19's first only if the learned switch benefit is high
    and the new region is not already within 2 m of a T19 region; T19's first two follow."""
    _, heads, _, _ = out
    sw = heads[:, HEADS.index('switch')].sigmoid().gather(1, full[:, :1])[:, 0]
    new = ~covered(full[:, :1], data['T19'])[:, 0]
    go = (sw > tau) & new
    alt = torch.cat([full[:, :1], data['T19'][:, :2]], 1)
    return torch.where(go[:, None], alt, data['T19'])


def strat_extra(out, data, full, tau):
    """Conditional extra hypothesis: slot 3 becomes T23's best region not within 2 m of T19's first two when the
    learned all-miss risk is high."""
    _, _, miss, _ = out
    ids = data['T19']
    keep = ids[:, :2]
    cand = full                                              # T23 ranked regions
    ok = ~covered(cand, keep)
    first_ok = torch.where(ok.any(1), ok.float().argmax(1), torch.zeros(len(ok), dtype=torch.long))
    pick = cand.gather(1, first_ok[:, None])
    go = (miss.sigmoid() > tau) & ok.any(1)
    return torch.where(go[:, None], torch.cat([keep, pick], 1), ids)


# ------------------------------------------------------------------------------------------- metrics
def per_walk(ids, data):
    d = (GRID[ids] - data['y'][:, None]).norm(dim=-1)
    ok = data['ok'].gather(1, ids)
    r = GRID[ids[:, 0]].norm(dim=-1)
    pd = (GRID[ids][:, :, None] - GRID[ids][:, None]).norm(dim=-1)
    return dict(d0=d[:, 0], within1=(d[:, 0] < 1).float(), first2=(d[:, 0] < 2).float(), any3=(d.min(1).values < 2).float(),
                over6=(d[:, 0] > 6).float(), valid=ok.float().mean(1), clear_hit=((d < 2) & ok).any(1).float(),
                pred_range=r, true_range=data['y'].norm(dim=-1), near_robot=(r < 2).float(),
                diversity=pd.sum((1, 2)) / 6)


def summary(pw):
    d0 = pw['d0'].numpy()
    out = dict(median=float(np.median(d0)), p90=float(np.percentile(d0, 90)))
    for k in ('within1', 'first2', 'any3', 'over6', 'valid', 'clear_hit', 'near_robot', 'diversity'):
        out[k] = float(pw[k].mean())
    out['pred_range_median'] = float(pw['pred_range'].median()); out['true_range_median'] = float(pw['true_range'].median())
    return out


def mass2(out, data):
    """Heatmap probability within 2 m of the truth (movement-claim metric)."""
    p = out[0].softmax(1)
    d = (GRID[None] - data['y'][:, None]).norm(dim=-1)
    return (p * (d < 2)).sum(1)

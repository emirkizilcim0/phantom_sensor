"""Transfer 23 Phase 6 sanity controls (train/val only, CPU).
  python -B t23_sanity.py plant <cue>       # build planted features: cue in {pos2d, motion, geom}
  python -B t23_sanity.py run <check>       # overfit | planted | random | curve | natural
Planted cues are written into the CLEAN rendered amplitude before receiver noise, then pass the whole receiver
pipeline (noise, amplitude, frozen T10 evidence, frozen T19 stack, the T23 window preprocessing)."""
import sys, json, time
import numpy as np
import torch
import t23_features as tf
import t23_train as T

OUT = tf.OUT
PLANT = tf.BASE / 'planted'
RES = OUT / 'sanity_results.json'
GA, GB = slice(0, 8), slice(44, 52)        # subcarrier groups carrying planted cues


def record(key, value):
    d = json.loads(RES.read_text()) if RES.exists() else {}
    d[key] = value
    RES.write_text(json.dumps(d, indent=1, default=float))
    print(key, json.dumps(value, default=float)[:800], flush=True)


def cue_gain(cue, trip, route, seed):
    """Multiplicative gain per (listen of route, walk, subcarrier). Uses the label only to WRITE the planted
    signal into the simulated channel (a positive control), never as an input."""
    y = trip['paths'][:, -1] - trip['poses'][2]                      # (8,2) final-frame target
    gain = np.ones((3, 8, 52), np.float32)
    rng = np.random.default_rng([seed, 77])
    if cue == 'pos2d':                                               # continuous 2-D position code, every listen
        gain[:, :, GA] *= np.exp(.35 * y[None, :, 0:1] / 4)
        gain[:, :, GB] *= np.exp(.35 * y[None, :, 1:2] / 4)
    elif cue == 'motion':                                            # side visible only as final - early difference
        r = rng.normal(0, .35, 8)
        s = np.sign(y[:, 0])
        gain[:2, :, GA] *= np.exp(r)[None, :, None]
        gain[2, :, GA] *= np.exp(r + .35 * s)[:, None]
    elif cue == 'geom':                                              # side of the robot->Tx line, every listen
        tx = trip['tx'] - trip['poses'][2]
        s = np.sign(tx[0] * y[:, 1] - tx[1] * y[:, 0])
        gain[:, :, GB] *= np.exp(.35 * s)[None, :, None]
    return gain


@torch.no_grad()
def plant(cue, split):
    PLANT.mkdir(parents=True, exist_ok=True)
    S = tf.stack()
    for row in tf.t.w.read(OUT / f'{split}.json'):
        name = row['name']
        dst = PLANT / f'{cue}_{name}.pt'
        if dst.exists():
            continue
        d = torch.load(tf.FEAT / f'{name}.pt', weights_only=False)
        trip = dict(np.load(tf.BASE / f'{name}_trip.npz'))
        radio = dict(np.load(tf.BASE / f'{name}_radio.npz'))
        noise = np.random.default_rng([row['seed'], 0, 121]).standard_normal((3, 8, 400, 52), dtype=np.float32)
        scale = .02 * radio['empty'].mean(-1)[:, :, None, None]
        clean = radio['clean'].copy()
        for route, lis in tf.LISTEN.items():
            g = cue_gain(cue, trip, route, row['seed'])
            for k, j in enumerate(lis):
                if route == 'stay' and j == 2:
                    continue                                          # shared final listen planted once
                clean[j] *= g[k][:, None, :]
        raw = np.abs(clean + scale * noise[[0, 1, 2, 0, 1]])
        new = dict(name=name, kind=d['kind'], labels=d['labels'], ok=d['ok'], connected=d['connected'],
                   wifi=torch.tensor(tf.window(raw)), geom=d['geom'], z={}, t19={})
        for route in tf.LISTEN:
            key = f'{route}_final'
            z = dict(d['z'][key])
            listens = torch.tensor(raw[tf.LISTEN[route]]).flatten(0, 1)
            adj, feat, _ = S['front'].radio_features(z['base'][0].repeat_interleave(8, 0), listens, z['tx'][0].repeat_interleave(8, 0))
            z['radio'] = adj.reshape(3, 8, -1).transpose(0, 1).contiguous()
            z['feat'] = feat.reshape(3, 8, -1).transpose(0, 1).contiguous()
            new['z'][key] = z
            r = tf.t19(z)
            new['t19'][key] = {k: (v.half() if v.is_floating_point() else v) for k, v in r.items()}
        torch.save(new, dst)
    print(cue, split, 'planted', flush=True)


def planted_data(cue, split, routes=('moving', 'stay')):
    rows = tf.t.w.read(OUT / f'{split}.json')
    parts = []
    for r in rows:
        d = torch.load(PLANT / f"{cue}_{r['name']}.pt", weights_only=False)
        for route in routes:
            parts.append(T.sample(d, route, 'final'))
    return T.collate(parts)


def natural_data(split, routes=('moving', 'stay')):
    blds = tf.load_split(split)
    return T.collate([T.sample(d, r, 'final') for d in blds for r in routes])


@torch.no_grad()
def side_scores(net, data, cfg):
    out = T.predict(net, data, cfg)
    p = out[0].softmax(1)
    G, y = T.GRID, data['y']
    tx = data['geo'][:, 2, 2:4]
    xside = ((p * (G[None, :, 0] * y[:, :1] > 0)).sum(1) > .5).float().mean().item()
    cross = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    gs = torch.sign(cross(tx, y))
    gside = ((p * (torch.sign(cross(tx[:, None], G[None])) == gs[:, None])).sum(1) > .5).float().mean().item()
    m = T.summary(T.per_walk(T.decode_full(out, data, tf.stack()['cfg19']), data))
    return dict(x_side=xside, tx_side=gside, mass2=T.mass2(out, data).mean().item(), first2=m['first2'], median=m['median'])


def probe(train, val):
    """Pipeline check: ridge regression from the encoder's static input (per-listen mean log amplitude minus its
    spectral mean) to the planted quantities; reports val R^2 for x, y."""
    def feats(d):
        w = d['wifi'].float().mean(2)                                    # (B,3,52)
        return (w - w.mean(-1, keepdim=True)).flatten(1).numpy()
    from sklearn.linear_model import Ridge
    X, V = feats(train), feats(val)
    out = {}
    for k in (0, 1):
        r = Ridge(1.).fit(X, train['y'][:, k].numpy())
        out['r2_' + 'xy'[k]] = float(r.score(V, val['y'][:, k].numpy()))
    return out


def run(check):
    torch.set_num_threads(3)
    base = dict(temporal='gru', film=True, steps=800, bs=64)
    if check == 'overfit':
        tr = natural_data('train', ('moving',))
        small = {k: v[:32] for k, v in tr.items()}
        net, info = T.fit(dict(base, name='overfit', steps=600, wd=0.), small, small, 0)
        out = T.predict(net, small, base)
        record('overfit_32', dict(final_train_ce=info['curve'][-1]['val_ce'], first_ce=info['curve'][0]['val_ce'],
                                  mass2=T.mass2(out, small).mean().item()))
    elif check == 'planted':
        # Planted cues are defined in world axes; D4 augmentation would mirror the labels but not the planted
        # channel, so positive controls (and their natural reference) train without augmentation.
        base = dict(base, augment=False)
        nat_tr, nat_va = natural_data('train'), natural_data('val')
        res = {}
        net, _ = T.fit(dict(base, name='natural'), nat_tr, nat_va, 0)
        res['natural_model_on_natural'] = side_scores(net, nat_va, base)
        for cue in ('pos2d', 'motion', 'geom'):
            tr, va = planted_data(cue, 'train'), planted_data(cue, 'val')
            r = dict(probe_after_pipeline=probe(tr, va))
            net, _ = T.fit(dict(base, name=cue), tr, va, 0)
            r['gru_film'] = side_scores(net, va, base)
            if cue == 'motion':
                fo = {k: v.clone() for k, v in va.items()}; fo['wifi'][:, :2] = fo['wifi'][:, 2:3]
                ftr = {k: v.clone() for k, v in tr.items()}; ftr['wifi'][:, :2] = ftr['wifi'][:, 2:3]
                net2, _ = T.fit(dict(base, name=cue + '_finalonly'), ftr, fo, 0)
                r['final_listen_only_trained'] = side_scores(net2, fo, base)
                net3, _ = T.fit(dict(base, temporal='mean', name=cue + '_mean'), tr, va, 0)
                r['mean_pool'] = side_scores(net3, va, dict(base, temporal='mean'))
            if cue == 'geom':
                g0 = {k: v.clone() for k, v in tr.items()}; g0['geo'] = torch.zeros_like(g0['geo'])
                v0 = {k: v.clone() for k, v in va.items()}; v0['geo'] = torch.zeros_like(v0['geo'])
                net2, _ = T.fit(dict(base, name=cue + '_nogeo'), g0, v0, 0)
                r['no_geometry'] = side_scores(net2, v0, base)
            res[cue] = r
            record('planted_' + cue, r)
        record('planted_natural_reference', res['natural_model_on_natural'])
    elif check == 'random':
        tr, va = natural_data('train'), natural_data('val')
        perm = tr['y'][torch.randperm(len(tr['y']), generator=torch.Generator().manual_seed(5))]
        net, info = T.fit(dict(base, name='random'), tr, va, 0, labels_perm=perm)
        out = T.predict(net, va, base)
        t19 = T.summary(T.per_walk(va['T19'], va))
        mm = T.summary(T.per_walk(T.decode_full(out, va, tf.stack()['cfg19']), va))
        record('random_labels', dict(val_first2=mm['first2'], val_median=mm['median'], t19_first2=t19['first2'],
                                     t19_median=t19['median'], val_mass2=T.mass2(out, va).mean().item()))
    elif check == 'pilot':
        # gradient/activation checks, dead Wi-Fi branch, no-person and permutation controls on val (pilot model)
        tr, va = natural_data('train'), natural_data('val')
        cfg = dict(base, name='pilot')
        net = T.make(cfg, tr['feat'].shape[-1]); T.norm_stats(net, tr)
        def grads(net):
            b = T.batches(tr, torch.arange(64))
            net.zero_grad(); T.loss_fn(T.forward(net, b, cfg), b, cfg)[0].backward()
            mods = dict(listen=net.listen, acc=net.acc, stem=net.stem, film=net.film, spatial=net.spatial, head=net.head)
            return {k: float(sum(p.grad.norm() ** 2 for p in v.parameters() if p.grad is not None) ** .5) for k, v in mods.items()}
        g0 = grads(net)
        net, info = T.fit(cfg, tr, va, 0)
        g1 = grads(net)
        out = T.predict(net, va, cfg)
        h = out[3]
        zero = {k: v.clone() for k, v in va.items()}; zero['wifi'] = torch.zeros_like(zero['wifi']); zero['feat'] = torch.zeros_like(zero['feat'])
        oz = T.predict(net, zero, cfg)
        blds = tf.load_split('val')
        res = dict(grad_init=g0, grad_trained=g1, h_std_across_walks=float(h.std(0).mean()), h_mean_abs=float(h.abs().mean()),
                   logit_change_wifi_zeroed=float((out[0] - oz[0]).abs().mean()), train_curve=info['curve'][::2])
        for cond in ('intact', 'nobody', 'all_swap', 'early_swap'):
            dd = T.collate([T.sample(d, 'moving', 'final', cond, T.partner_of(d)) for d in blds])
            o = T.predict(net, dd, cfg)
            res['moving_' + cond] = dict(mass2=T.mass2(o, dd).mean().item(), **{k: v for k, v in T.summary(T.per_walk(T.decode_full(o, dd, tf.stack()['cfg19']), dd)).items() if k in ('first2', 'median', 'p90', 'over6')})
        record('pilot_diagnostics', res)
    elif check == 'curve':
        tr, va = natural_data('train'), natural_data('val')
        nb = int(tr['y'].shape[0] / 16)
        res = {}
        for frac in (.25, .5, 1.):
            keep = torch.arange(len(tr['y'])) < int(frac * nb) * 16
            sub = {k: v[keep] for k, v in tr.items()}
            net, info = T.fit(dict(base, name=f'curve{frac}'), sub, va, 0)
            out = T.predict(net, va, base)
            res[str(frac)] = dict(buildings=int(frac * nb), val_ce=info['curve'][-1]['val_ce'], best_val=info['best_val'],
                                  mass2=T.mass2(out, va).mean().item())
        record('learning_curve', res)


if __name__ == '__main__':
    if sys.argv[1] == 'plant':
        torch.set_num_threads(3)
        for split in ('train', 'val'):
            plant(sys.argv[2], split)
    else:
        run(sys.argv[2])

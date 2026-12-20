"""Transfer 23 screening, decisive training, validation-only selection, locking and frozen evaluation.
  python -B t23_eval.py screen            # 1-seed architecture/objective screen (train -> val)
  python -B t23_eval.py decisive          # 3 seeds: selected T23 + map-only twin
  python -B t23_eval.py select            # strategies and thresholds on val (ensemble), writes choice.json
  python -B t23_eval.py lock              # hashes code, weights, choice, FROZEN_RULES.md -> lock.json
  python -B t23_eval.py test <split>      # frozen evaluation on test | matched (after lock)"""
import sys, json, hashlib, time
from pathlib import Path
import numpy as np
import torch
import t23_features as tf
import t23_train as T

OUT = tf.OUT
WDIR = OUT / 'weights'
SEEDS = (2301, 2311, 2321)
BASE_CFG = dict(temporal='gru', film=True, inputs='both', objective='ce', steps=1500, bs=64, lr=2e-3, wd=.02)
SCREEN = {
    'gru': {}, 'attn': dict(temporal='attn'), 'mean': dict(temporal='mean'),
    'gru_feat_only': dict(inputs='feat'), 'gru_nofilm': dict(film=False),
    'gru_cvar': dict(objective='cvar'), 'gru_exp': dict(objective='exp'),
    'map_only': dict(temporal='none'),
}


def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=1, default=float))


def read(name):
    return json.loads((OUT / name).read_text())


_DATA = {}
def data(split, cond='intact'):
    if (split, cond) not in _DATA:
        _DATA[split, cond] = T.dataset(split, cond=cond)
    return _DATA[split, cond]


def data_for(name, split):
    return data(split, 'map_only' if name == 'map_only' else 'intact')


def val_summary(out, va):
    """Validation summary on moving routes (causal and final LiDAR) for the full T23 decode."""
    res = {}
    for mode in (0, 1):
        keep = (va['route'] == 0) & (va['mode'] == mode)
        sub = {k: v[keep] for k, v in va.items()}
        o = tuple(x[keep] for x in out)
        ids = T.decode_full(o, sub, tf.stack()['cfg19'])
        res[T.MODES[mode]] = dict(T23=T.summary(T.per_walk(ids, sub)), T19=T.summary(T.per_walk(sub['T19'], sub)),
                                  mass2=T.mass2(o, sub).mean().item())
    return res


def screen():
    torch.set_num_threads(4)
    rec = read('screen.json') if (OUT / 'screen.json').exists() else {}
    for name, over in SCREEN.items():
        if name in rec:
            continue
        tr, _ = data_for(name, 'train'); va, _ = data_for(name, 'val')
        cfg = dict(BASE_CFG, **over, name=name)
        tic = time.time()
        net, info = T.fit(cfg, tr, va, SEEDS[0], log=False)
        out = T.predict(net, va, cfg)
        moving = va['route'] == 0
        _, ce = T.loss_fn(tuple(x[moving] for x in out), {k: v[moving] for k, v in va.items()}, cfg)
        rec[name] = dict(cfg=cfg, best_val=info['best_val'], step=info['step'], val_ce_moving=ce.item(),
                         summary=val_summary(out, va), minutes=round((time.time() - tic) / 60, 1), curve=info['curve'])
        WDIR.mkdir(exist_ok=True)
        torch.save(net.state_dict(), WDIR / f'screen_{name}_{SEEDS[0]}.pt')
        save('screen.json', rec)
        print(name, rec[name]['val_ce_moving'], rec[name]['summary']['causal']['T23'], flush=True)
    # Selection rule (TRAINING_DESIGN.md): lowest moving-route validation heat CE among Wi-Fi models.
    cands = {k: v for k, v in rec.items() if k != 'map_only'}
    best = min(cands, key=lambda k: cands[k]['val_ce_moving'])
    save('selection.json', dict(rule='lowest moving-route validation heatmap cross-entropy (seed 2301) among Wi-Fi models',
                                selected=best, val_ce={k: v['val_ce_moving'] for k, v in rec.items()}))
    print('selected', best, flush=True)


def decisive():
    torch.set_num_threads(4)
    sel = read('selection.json')['selected']
    rec = read('decisive.json') if (OUT / 'decisive.json').exists() else {}
    for name in (sel, 'map_only'):
        tr, _ = data_for(name, 'train'); va, _ = data_for(name, 'val')
        cfg = dict(BASE_CFG, **SCREEN[name], name=name)
        for seed in SEEDS:
            key = f'{name}_{seed}'
            if key in rec:
                continue
            src = WDIR / f'screen_{name}_{seed}.pt'
            if seed == SEEDS[0] and src.exists():
                net = T.make(cfg, tr['feat'].shape[-1]); net.load_state_dict(torch.load(src)); info = dict(reused=True)
            else:
                net, info = T.fit(cfg, tr, va, seed)
            torch.save(net.state_dict(), WDIR / f'{key}.pt')
            rec[key] = dict(cfg=cfg, info={k: v for k, v in info.items() if k != 'curve'})
            save('decisive.json', rec)
            print(key, flush=True)


def ensemble(name, feat_dim):
    cfg = dict(BASE_CFG, **SCREEN[name], name=name)
    nets = []
    for seed in SEEDS:
        net = T.make(cfg, feat_dim); net.load_state_dict(torch.load(WDIR / f'{name}_{seed}.pt')); nets.append(net.eval())
    return cfg, nets


@torch.no_grad()
def run_ens(nets, cfg, d):
    outs = [T.predict(n, d, cfg) for n in nets]
    logits = torch.stack([o[0].log_softmax(1) for o in outs]).mean(0)
    heads = torch.stack([o[1] for o in outs]).mean(0)
    miss = torch.stack([o[2] for o in outs]).mean(0)
    h = torch.stack([o[3] for o in outs]).mean(0)
    return logits, heads, miss, h


# --------------------------------------------------------------------------------------------- strategies
GRIDS = dict(A=[(l, mg) for l in (0., .25, .5, 1., 2.) for mg in (0., .02, .05, .1, .2, .3)],
             B=[(tau,) for tau in (.3, .4, .5, .6, .7, .8, .9)],
             C=[(tau,) for tau in (.2, .3, .4, .5, .6, .7, .8)],
             D=[(g, r, b) for g in (.35, .7, 1.1, 1.6) for r in (0., .6, 1.2, 2.) for b in (.3, .8, 1.6, 2.5)])


def apply(strategy, params, out, d):
    if strategy == 'T19':
        return d['T19']
    if strategy == 'A':
        return T.strat_reorder(out, d, *params)
    if strategy == 'D':
        ids, _ = T.m.rank(T.raw23(out, d), tf.stack()['dec'], params)
        return ids
    full = T.decode_full(out, d, read('choice.json')['D_decoder'])     # val-chosen T23 ranking for B and C
    if strategy == 'B':
        return T.strat_replace(out, d, full, *params)
    if strategy == 'C':
        return T.strat_extra(out, d, full, *params)


def select():
    torch.set_num_threads(4)
    va, _ = data('val')
    sel = read('selection.json')['selected']
    cfg, nets = ensemble(sel, va['feat'].shape[-1])
    keep = va['route'] == 0                                     # moving routes, both LiDAR modes (256 walks)
    d = {k: v[keep] for k, v in va.items()}
    out = run_ens(nets, cfg, d)
    base = T.summary(T.per_walk(d['T19'], d))
    def score(s):
        return s['p90'] + 10 * s['over6']
    def eligible(s):
        return (s['first2'] >= base['first2'] and s['within1'] >= base['within1'] and s['any3'] >= base['any3']
                and s['median'] <= base['median'] and s['valid'] >= base['valid'] - .02)
    trials = {}
    best_D = min(GRIDS['D'], key=lambda p: score(T.summary(T.per_walk(apply('D', p, out, d), d))))
    choice = dict(D_decoder=list(best_D))
    save('choice.json', choice)                                   # B and C use the val-chosen full decode
    for st in ('A', 'B', 'C', 'D'):
        rows = []
        for p in GRIDS[st]:
            s = T.summary(T.per_walk(apply(st, p, out, d), d))
            rows.append(dict(params=list(p), summary=s, eligible=eligible(s), score=score(s)))
        trials[st] = rows
        ok = [r for r in rows if r['eligible']]
        choice[st] = (min(ok, key=lambda r: r['score']) if ok else None)
    elig = {st: c for st, c in choice.items() if st in 'ABCD' and isinstance(c, dict) and c['score'] < score(base) - 1e-9}
    primary = min(elig, key=lambda st: (elig[st]['score'], 'ABCD'.index(st))) if elig else 'T19'
    choice['primary'] = primary
    choice['T19_val'] = base
    choice['rule'] = ('strategy/threshold minimising P90 + 10*over6 on validation moving routes (both LiDAR modes) '
                      'subject to no decrease in first2, within1, any3, no median increase, validity within 2 points; '
                      'primary = best eligible strategy beating T19, else the T19-preserving fallback')
    save('choice.json', choice)
    save('selection_trials.json', trials)
    print('primary', primary, {k: (v['params'], v['summary']) if isinstance(v, dict) and 'params' in v else v for k, v in choice.items() if k in 'ABCD'}, flush=True)


def lock():
    root = Path(__file__).resolve().parents[2]
    files = [Path(__file__).with_name(f't23_{k}.py') for k in ('data', 'features', 'train', 'eval', 'ledger')]
    files += [root / 'models/movement_fusion.py', OUT / 'FROZEN_RULES.md', OUT / 'choice.json', OUT / 'selection.json']
    files += sorted(WDIR.glob('*_23*.pt'))
    h = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    if (OUT / 'lock.json').exists():
        assert read('lock.json') == h, 'lock mismatch'
        return h
    save('lock.json', h)
    return h


# --------------------------------------------------------------------------------------------- evaluation
def boot_idx(nb, seed, n=5000):
    return np.random.default_rng(seed).integers(nb, size=(n, nb))


def stat(name, v, w=None):
    if name == 'median':
        return np.median(v)
    if name == 'p90':
        return np.percentile(v, 90)
    return v.mean()


def per_building(arr, bld, nb):
    return [arr[bld == b] for b in range(nb)]


def compare(a, b, bld, draws, metric):
    """Paired whole-building bootstrap of stat(a) - stat(b); every walk of a drawn building is included."""
    nb = draws.shape[1]
    A, B = per_building(a, bld, nb), per_building(b, bld, nb)
    point = stat(metric, a) - stat(metric, b)
    diffs = np.empty(len(draws))
    for i, row in enumerate(draws):
        diffs[i] = stat(metric, np.concatenate([A[j] for j in row])) - stat(metric, np.concatenate([B[j] for j in row]))
    return [float(point), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]


METRICS = ('median', 'p90', 'over6', 'within1', 'first2', 'any3', 'valid', 'clear_hit', 'near_robot', 'diversity')


def walk_metrics(ids, d):
    pw = T.per_walk(ids, d)
    return {k: (pw['d0'] if k in ('median', 'p90') else pw[k]).numpy() for k in METRICS}


def auc(score, truth):
    from sklearn.metrics import roc_auc_score
    truth = np.asarray(truth).astype(int)
    return float(roc_auc_score(truth, score)) if 0 < truth.sum() < len(truth) else float('nan')


def other_offsets(blds, b, route):
    j = (b + 1) % len(blds)
    return blds[j]['geom'][route]


def conditioned(d, route, mode, cond, blds, b):
    part = T.partner_of(d)
    if cond != 'shuffled_pose':
        return T.sample(d, route, mode, cond, part)
    # Early stop poses (offsets, headings, motion) from another building's route; Tx-final kept.
    other = other_offsets(blds, b, route)
    g = d['geom'][route].clone()
    txf = g[2, 2:4].clone()
    g[:, 0:2] = other[:, 0:2]; g[:, 4:6] = other[:, 4:6]; g[:, 11:15] = other[:, 11:15]
    g[:, 2:4] = txf[None] - g[:, 0:2]
    dd = dict(d); dd['geom'] = dict(d['geom']); dd['geom'][route] = g
    z = dict(d['z'][f'{route}_{mode}']); z['tx'] = g[:, 2:4].expand(8, -1, -1).clone()
    dd['z'] = dict(d['z']); dd['z'][f'{route}_{mode}'] = z
    return T.sample(dd, route, mode, 'tx_changed', part)


CONDS = {('moving', 'final'): ('intact', 'early_swap', 'final_swap', 'all_swap', 'final_only', 'map_only', 'wifi_only',
                               'nobody', 'geometry_only', 'shuffled_pose'),
         ('stay', 'final'): ('intact', 'early_swap', 'final_swap', 'all_swap', 'map_only', 'nobody'),
         ('moving', 'causal'): ('intact', 'early_swap', 'all_swap', 'map_only'),
         ('stay', 'causal'): ('intact', 'early_swap')}


def test(split):
    torch.set_num_threads(4)
    lock()
    rules = (OUT / 'FROZEN_RULES.md').read_text()
    assert 'FROZEN' in rules
    blds = tf.load_split(split)
    nb = len(blds)
    choice = read('choice.json')
    sel = read('selection.json')['selected']
    F = blds[0]['z']['moving_final']['feat'].shape[-1]
    cfg, nets = ensemble(sel, F)
    mcfg, mnets = ensemble('map_only', F)
    draws = boot_idx(nb, 2323 if split == 'test' else 2324)
    rows, arrays = {}, {}
    for (route, mode), conds in CONDS.items():
        for cond in conds:
            parts = [conditioned(d, route, mode, cond, blds, b) for b, d in enumerate(blds)]
            dd = T.collate(parts)
            bld = np.repeat(np.arange(nb), 8)
            out = run_ens(nets, cfg, dd)
            key = f'{route}_{mode}_{cond}'
            res = dict(mass2=T.mass2(out, dd).numpy())
            picks = {'T19': dd['T19'], 'T21': dd['T21'], 'T14map': dd['T14map']}
            for st in ('A', 'B', 'C', 'D'):
                c = choice.get(st)
                if c is not None:
                    picks['T23' + st] = apply(st, c['params'], out, dd)
            picks['T23'] = picks.get('T23' + choice['primary'], dd['T19']) if choice['primary'] != 'T19' else dd['T19']
            if cond == 'intact':
                mdd = T.collate([T.sample(d, route, mode, 'map_only', T.partner_of(d)) for d in blds])
                mo = run_ens(mnets, mcfg, mdd)
                picks['map_twin'] = T.decode_full(mo, mdd, tf.stack()['cfg19'])
                res['map_twin_mass2'] = T.mass2(mo, mdd).numpy()
                H = {k: out[1][:, i].sigmoid() for i, k in enumerate(T.HEADS)}
                first = picks['T23'][:, :1]
                d0 = (T.GRID[first[:, 0]] - dd['y']).norm(dim=-1)
                dall = (T.GRID[dd['T19']] - dd['y'][:, None]).norm(dim=-1)
                res['conf'] = dict(hit2_auc=auc(H['hit2'].gather(1, first)[:, 0].numpy(), (d0 < 2).numpy()),
                                   far6_auc=auc(H['far6'].gather(1, first)[:, 0].numpy(), (d0 > 6).numpy()),
                                   miss_auc=auc(out[2].sigmoid().numpy(), (dall.min(1).values > 2).numpy()),
                                   far6_mean_pred=float(H['far6'].gather(1, first).mean()), far6_rate=float((d0 > 6).float().mean()))
                arrays[key + '_y'] = dd['y'].numpy()
            for k, ids in picks.items():
                res[k] = walk_metrics(ids, dd)
                arrays[f'{key}_{k}_ids'] = ids.numpy()
            rows[key] = res
            print(split, key, {k: round(float(np.median(v['median'])) if False else float(np.percentile(v['p90'], 90)), 2)
                               for k, v in res.items() if isinstance(v, dict) and 'p90' in v}, flush=True)
    bld = np.repeat(np.arange(nb), 8)
    def summ(r):
        return {m: float(stat(m, r[m])) for m in METRICS}
    report = dict(split=split, buildings=nb, walks=8 * nb, primary_strategy=choice['primary'], selected_model=sel,
                  scores={k: {p: summ(v) for p, v in r.items() if isinstance(v, dict) and 'p90' in v} for k, r in rows.items()},
                  mass2={k: float(r['mass2'].mean()) for k, r in rows.items()},
                  confidence={k: r['conf'] for k, r in rows.items() if 'conf' in r})
    # Primary comparisons (deployment setting: moving route, causal LiDAR) and the final-LiDAR replicate.
    deltas = {}
    for setting in ('moving_causal_intact', 'moving_final_intact', 'stay_final_intact'):
        r = rows[setting]
        for k in [p for p in r if isinstance(r[p], dict) and 'p90' in r[p] and p != 'T19']:
            deltas[f'{setting}:{k}-T19'] = {m: compare(r[k][m], r['T19'][m], bld, draws, m) for m in METRICS}
    # Movement / Wi-Fi claim on the frozen T23 ensemble, final LiDAR, metric = heatmap mass within 2 m.
    M = lambda k: rows[k]['mass2']
    claim = {
        'moving_minus_stationary': compare(M('moving_final_intact'), M('stay_final_intact'), bld, draws, 'mean'),
        'moving_intact_minus_early_swap': compare(M('moving_final_intact'), M('moving_final_early_swap'), bld, draws, 'mean'),
        'stationary_intact_minus_early_swap': compare(M('stay_final_intact'), M('stay_final_early_swap'), bld, draws, 'mean'),
        'interaction': compare(M('moving_final_intact') - M('moving_final_early_swap'),
                               M('stay_final_intact') - M('stay_final_early_swap'), bld, draws, 'mean'),
        'moving_intact_minus_shuffled_pose': compare(M('moving_final_intact'), M('moving_final_shuffled_pose'), bld, draws, 'mean'),
        'moving_intact_minus_map_only': compare(M('moving_final_intact'), M('moving_final_map_only'), bld, draws, 'mean'),
        'moving_intact_minus_map_twin': compare(M('moving_final_intact'), rows['moving_final_intact']['map_twin_mass2'], bld, draws, 'mean'),
        'moving_intact_minus_nobody': compare(M('moving_final_intact'), M('moving_final_nobody'), bld, draws, 'mean'),
        'moving_intact_minus_all_swap': compare(M('moving_final_intact'), M('moving_final_all_swap'), bld, draws, 'mean'),
        'moving_intact_minus_final_swap': compare(M('moving_final_intact'), M('moving_final_final_swap'), bld, draws, 'mean'),
        'moving_intact_minus_final_only': compare(M('moving_final_intact'), M('moving_final_final_only'), bld, draws, 'mean'),
        # deployment-realistic attribution (causal LiDAR)
        'causal_wifi_early_effect': compare(M('moving_causal_intact'), M('moving_causal_early_swap'), bld, draws, 'mean'),
        'causal_wifi_all_effect': compare(M('moving_causal_intact'), M('moving_causal_all_swap'), bld, draws, 'mean'),
        'lidar_gain_moving': compare(M('moving_causal_intact'), M('moving_final_intact'), bld, draws, 'mean'),
        'wifi_lidar_interaction': compare(M('moving_causal_intact') - M('moving_causal_all_swap'),
                                          M('moving_final_intact') - M('moving_final_all_swap'), bld, draws, 'mean'),
        'deploy_moving_causal_minus_stationary_causal': compare(M('moving_causal_intact'), M('stay_causal_intact'), bld, draws, 'mean'),
    }
    # T19 first2 under the same Wi-Fi controls (secondary, frozen baseline)
    first = lambda k, p='T19': rows[k][p]['first2']
    claim_t19 = {'T19_moving_minus_stationary_first2': compare(first('moving_final_intact'), first('stay_final_intact'), bld, draws, 'mean'),
                 'T19_moving_intact_minus_early_swap_first2': compare(first('moving_final_intact'), first('moving_final_early_swap'), bld, draws, 'mean'),
                 'T23_moving_minus_stationary_first2': compare(first('moving_final_intact', 'T23'), first('stay_final_intact', 'T23'), bld, draws, 'mean'),
                 'T23_moving_intact_minus_early_swap_first2': compare(first('moving_final_intact', 'T23'), first('moving_final_early_swap', 'T23'), bld, draws, 'mean')}
    report.update(deltas=deltas, movement=claim, movement_first2=claim_t19)
    save(f'{split}_report.json', report)
    np.savez_compressed(OUT / f'{split}_predictions.npz', **arrays,
                        **{f'{k}__{p}__{m}': v[m] for k, r in rows.items() for p, v in r.items() if isinstance(v, dict) and 'p90' in v for m in ('median',)},
                        **{f'{k}__mass2': r['mass2'] for k, r in rows.items()})
    print('done', split, flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'screen': screen()
    elif cmd == 'decisive': decisive()
    elif cmd == 'select': select()
    elif cmd == 'lock': print(lock())
    elif cmd == 'test': test(sys.argv[2])

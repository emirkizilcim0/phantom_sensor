"""Transfer 23 post-evaluation reporting (after the frozen test): failure categories, strata, plots, examples.
  python -B t23_report.py"""
import json, io
import numpy as np
import torch
import t23_features as tf
from t21_fit import t

OUT = tf.OUT
GRID = t.GRID.numpy()
FIG = OUT / 'figures'
CATS = ('7_invalid', '1_ranked_wrong', '5_stale', '3_wifi_ignored', '4_wifi_misleading', '6_map_prior', '2_all_miss')
SUBS = ('wrong_hemisphere', 'range_error_correct_bearing', 'near_robot_collapse', 'all_over6', 'no_body_effect')


def body_effect(split):
    """Per walk and route: True if any of the route's clean listens shows a body effect."""
    out = []
    for r in tf.t.w.read(OUT / f'{split}.json'):
        c = np.load(tf.BASE / f"{r['name']}_radio.npz")['clean']                 # (5,8,400,52)
        rel = (c.std(2) / (c.mean(2) + 1e-12)).max(-1)                           # (5,8)
        out.append(dict(moving=(rel[[0, 1, 2]] > 1e-6).any(0), stay=(rel[[3, 4, 2]] > 1e-6).any(0)))
    return out


def first_err(P, key, y):
    return np.linalg.norm(GRID[P[key][:, 0]] - y, axis=1) if key in P else None


def categories(P, setting, picker, y, ok, conn, effect):
    """The specification's seven categories (FROZEN_RULES.md order), plus non-exclusive sub-diagnostics."""
    route, mode = setting.split('_')[:2]
    ids = P[f'{setting}_{picker}_ids']
    pts = GRID[ids]
    d = np.linalg.norm(pts - y[:, None], axis=-1)
    stale = first_err(P, f'{route}_final_final_only_{picker}_ids', y)
    wonly = first_err(P, f'{route}_final_wifi_only_{picker}_ids', y)
    mkey = f'{route}_{mode}_map_only_{picker}_ids'
    monly = first_err(P, mkey, y)
    mpts = GRID[P[mkey][:, 0]] if mkey in P else None
    first = pts[:, 0]
    bear = np.abs(np.angle((first[:, 0] + 1j * first[:, 1]) / (y[:, 0] + 1j * y[:, 1])))
    cat = np.full(len(y), 'hit', dtype=object)
    sub = {k: np.zeros(len(y), bool) for k in SUBS}
    for i in range(len(y)):
        if d[i, 0] <= 2:
            continue
        c0 = ids[i, 0]
        if not (ok[i, c0] and conn[i, c0]): cat[i] = '7_invalid'
        elif d[i, 1:].min() <= 2: cat[i] = '1_ranked_wrong'
        elif stale is not None and stale[i] <= 2: cat[i] = '5_stale'
        elif wonly is not None and wonly[i] <= 2: cat[i] = '3_wifi_ignored'
        elif monly is not None and (monly[i] <= 2 or monly[i] <= d[i, 0] - 2): cat[i] = '4_wifi_misleading'
        elif mpts is not None and np.linalg.norm(mpts[i] - first[i]) <= 2: cat[i] = '6_map_prior'
        else: cat[i] = '2_all_miss'
        sub['wrong_hemisphere'][i] = bear[i] > np.pi / 2
        sub['range_error_correct_bearing'][i] = bear[i] <= np.pi / 2
        sub['near_robot_collapse'][i] = np.linalg.norm(first[i]) < np.linalg.norm(y[i]) - 2
        sub['all_over6'][i] = d[i].min() > 6
        sub['no_body_effect'][i] = not effect[i]
    return cat, d, sub


def run(splits=('test', 'matched'), tag=''):
    FIG.mkdir(exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    summary = {}
    for split in splits:
        rep = json.loads((OUT / f'{split}_report.json').read_text())
        P = np.load(OUT / f'{split}_predictions.npz')
        blds = tf.load_split(split)
        eff = body_effect(split)
        S = {}
        for setting in ('moving_causal_intact', 'moving_final_intact'):
            route = setting.split('_')[0]
            y = P[setting + '_y']
            ok = np.concatenate([b['ok'].numpy()[None].repeat(8, 0) for b in blds])
            conn = np.concatenate([b['connected'].numpy()[None].repeat(8, 0) for b in blds])
            effect = np.concatenate([e[route] for e in eff])
            txd = np.concatenate([np.full(8, float(np.linalg.norm(b['geom'][route][2, 2:4].numpy()))) for b in blds])
            S[setting] = {}
            for picker in ('T19', 'T23', 'T21', 'map_twin', 'T14map'):
                key = f'{setting}_{picker}_ids'
                if key not in P:
                    continue
                cat, d, sub = categories(P, setting, picker, y, ok, conn, effect)
                counts = {c: int((cat == c).sum()) for c in CATS}
                big = d[:, 0] > 6
                counts_big = {c: int(((cat == c) & big).sum()) for c in CATS}
                subs = {k: int(v.sum()) for k, v in sub.items()}
                subs_big = {k: int((v & big).sum()) for k, v in sub.items()}
                strata = {}
                for name, mask in (('tx_near', txd <= 2.5), ('tx_far', txd > 2.5), ('person_near', np.linalg.norm(y, axis=1) <= 4),
                                   ('person_far', np.linalg.norm(y, axis=1) > 4)):
                    dd = d[mask, 0]
                    strata[name] = dict(n=int(mask.sum()), median=float(np.median(dd)), p90=float(np.percentile(dd, 90)),
                                        first2=float((dd < 2).mean()), over6=float((dd > 6).mean()))
                S[setting][picker] = dict(failures=int((cat != 'hit').sum()), categories=counts, categories_over6=counts_big,
                                          sub_diagnostics=subs, sub_diagnostics_over6=subs_big,
                                          no_body_effect_walks=int((~effect).sum()), strata=strata)
        summary[split] = S
        # Error CDF figure
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        for a, setting in zip(ax, ('moving_causal_intact', 'moving_final_intact')):
            y = P[setting + '_y']
            for picker, col in (('T19', '#555555'), ('T23', '#d0612a'), ('T21', '#4a7bb7'), ('map_twin', '#7aa457')):
                key = f'{setting}_{picker}_ids'
                if key in P:
                    d0 = np.sort(np.linalg.norm(GRID[P[key][:, 0]] - y, axis=1))
                    a.plot(d0, np.arange(1, len(d0) + 1) / len(d0), label=picker, color=col, lw=1.6)
            a.axvline(2, color='#bbbbbb', lw=.8); a.axvline(6, color='#bbbbbb', lw=.8)
            a.set_title(f'{split}: {setting.replace("_intact", "")}', fontsize=10)
            a.set_xlabel('first-region error (m)'); a.set_ylabel('share of walks'); a.set_xlim(0, 10)
            a.spines[['top', 'right']].set_visible(False)
        ax[0].legend(frameon=False, fontsize=8)
        fig.tight_layout(); fig.savefig(FIG / f'{split}_error_cdf.png', dpi=130); plt.close(fig)
        # Movement controls figure (heatmap mass within 2 m)
        keys = [k for k in rep['mass2'] if k.startswith('moving_final') or k.startswith('stay_final')]
        fig, ax = plt.subplots(figsize=(9, 3.6))
        vals = [rep['mass2'][k] for k in keys]
        ax.bar(range(len(keys)), vals, color=['#d0612a' if k.startswith('moving') else '#4a7bb7' for k in keys])
        ax.set_xticks(range(len(keys))); ax.set_xticklabels([k.replace('_final_', '\n') for k in keys], fontsize=7, rotation=60)
        ax.set_ylabel('heatmap mass within 2 m'); ax.set_title(f'{split}: Wi-Fi controls, final LiDAR (orange moving, blue stationary)', fontsize=10)
        ax.spines[['top', 'right']].set_visible(False)
        fig.tight_layout(); fig.savefig(FIG / f'{split}_controls.png', dpi=130); plt.close(fig)
        # Examples: two largest T23 gains and two largest losses vs T19 (moving causal)
        setting = 'moving_causal_intact'
        y = P[setting + '_y']
        d19 = np.linalg.norm(GRID[P[f'{setting}_T19_ids'][:, 0]] - y, axis=1)
        d23 = np.linalg.norm(GRID[P[f'{setting}_T23_ids'][:, 0]] - y, axis=1)
        order = np.argsort(d23 - d19)
        ex = list(order[:2]) + list(order[-2:])
        fig, ax = plt.subplots(1, 4, figsize=(13, 3.4))
        for a, i in zip(ax, ex):
            b = blds[i // 8]
            scan = b['z']['moving_causal']['scan'][i % 8, 2].float().numpy()
            a.imshow(scan[0] - .5 * scan[1], origin='lower', extent=[-7.2, 7.2, -7.2, 7.2], cmap='Greys', vmin=-.6, vmax=1)
            for picker, col, mk in (('T19', '#333333', 'o'), ('T23', '#d0612a', 's')):
                pts = GRID[P[f'{setting}_{picker}_ids'][i]]
                a.scatter(pts[:, 0], pts[:, 1], s=[60, 30, 15], marker=mk, facecolors='none', edgecolors=col, label=picker)
            a.scatter(*y[i], marker='*', s=90, color='#2a9d5c', label='person')
            a.scatter(0, 0, marker='^', s=50, color='#4a7bb7', label='robot')
            a.set_title(f'{b["name"]} w{i % 8}: T19 {d19[i]:.1f} m, T23 {d23[i]:.1f} m', fontsize=8)
            a.set_xticks([]); a.set_yticks([])
        ax[0].legend(fontsize=6, frameon=False, loc='lower left')
        fig.tight_layout(); fig.savefig(FIG / f'{split}_examples.png', dpi=130); plt.close(fig)
        summary[split]['examples'] = [dict(walk=int(i), building=blds[i // 8]['name'], T19_m=float(d19[i]), T23_m=float(d23[i])) for i in ex]
    (OUT / f'failure_analysis{tag}.json').write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps({s: {k: v['T23']['categories'] for k, v in summary[s].items() if k != 'examples' and 'T23' in v} for s in summary}, indent=0))


if __name__ == '__main__':
    import sys
    torch.set_num_threads(2)
    if len(sys.argv) > 1:
        run(tuple(sys.argv[1:]), '_' + '_'.join(sys.argv[1:]))
    else:
        run()

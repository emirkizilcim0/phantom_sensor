"""Post-fit comparisons. No fitting or parameter selection on evaluation examples."""
import json
import numpy as np
from familiar_score import OUT, norm, group_ci, metrics


def compare(part):
    with np.load(OUT/f'{part}.npz') as a, np.load(OUT/'late'/f'{part}.npz') as b:
        d = {**dict(a), **dict(b)}
    y = d['tgt']
    rooms = json.loads((OUT/'split.json').read_text())
    ri = d['rows'][:,0].astype(int)
    area = np.array([rooms[list(rooms)[i]]['area'] for i in ri])
    res = {}
    for m,name in enumerate(('breathing','sway','shift','all')):
        use = d['rows'][:,3]==m if m!=3 else np.ones(len(y),bool)
        sub = {}
        for k in ('geometry','map','context','v6','fusion','fusion_swap','fusion_off'):
            e = norm(d[k]-y)[use]
            s = metrics(e, ((d[k]+7.2)//2.4 == (y+7.2)//2.4).all(1)[use])
            if k in ('fusion','v6'):
                dest = d['alt'][use]
                p,sw = d[k][use],d[k+'_swap'][use]
                s.update(toward=float((norm(sw-dest)<norm(p-dest)).mean()),
                         shift=float(np.median(norm(sw-p))),delta_median={})
                for ref in (('context','geometry','map') if k=='fusion' else ('geometry',)):
                    e0 = norm(d[ref]-y)[use]
                    diff = dict(gain=float(np.median(e0)-np.median(e)),
                                improved_rooms=sum(int(np.median(e0[ri[use]==g])>np.median(e[ri[use]==g])) for g in range(10)))
                    if name=='all':
                        diff.update(rooms95=group_ci(e0,e,ri[use]),buildings95=group_ci(e0,e,area[use]))
                    s['delta_median'][ref]=diff
            sub[k]=s
        sub['weights'] = d['weights'][use].mean(0).tolist()
        print(part,name, {k: (round(sub[k]['median'],3),round(sub[k]['within1'],3)) for k in ('geometry','context','fusion','fusion_swap')},
              round(sub['fusion']['toward'],3))
        res[name]=sub
    print('full comparisons',res['all']['fusion'])
    return res


if __name__ == '__main__':
    scores={p:compare(p) for p in ('l1','l2')}
    (OUT/'late'/'scores.json').write_text(json.dumps(scores,indent=2))

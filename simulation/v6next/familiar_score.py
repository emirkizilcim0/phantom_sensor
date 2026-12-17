"""CPU-only paired evaluation for familiar_01. Reads only frozen predictions."""
import json
import numpy as np
from familiar_plan import OUT


def norm(x):
    return np.linalg.norm(x,axis=-1)


def group_ci(a,b,groups):
    rng = np.random.default_rng(1181)
    ids = [np.flatnonzero(groups==g) for g in np.unique(groups)]
    samples = []
    for draw in rng.integers(0,len(ids),(4000,len(ids))):
        idx = np.concatenate([ids[i] for i in draw])
        samples.append(np.median(a[idx])-np.median(b[idx]))
    return np.quantile(samples,[.025,.975]).tolist()


def metrics(e, zone):
    return dict(median=float(np.median(e)),mean=float(e.mean()),p90=float(np.quantile(e,.9)),
                within1=float((e<=1).mean()),within2=float((e<=2).mean()),
                over5=float((e>5).mean()),zone=float(zone.mean()))


def check(part, setup, selection):
    with np.load(OUT/f'{part}.npz') as f:
        z = {k:f[k] for k in f.files}
    y,alt = z.pop('tgt'),z.pop('alt')
    rows, peak = z.pop('rows'), z.pop('peak')
    ri,q,donor,kind = rows[:,:4].astype(int).T
    room_ids = list(setup)
    areas = np.array([setup[room_ids[i]]['area'] for i in ri])
    assert (norm(y-alt)>=1-1e-5).all()
    for i,room in enumerate(room_ids):
        assert set(q[ri==i])==set(donor[ri==i])==set(setup[room]['train' if part=='l1' else 'test'])
    p,base = selection['primary'], selection['baseline']
    errors = {k:norm(v-y) for k,v in z.items()}
    zone = lambda pts: np.floor((pts+7.2)/2.4).astype(int)
    err,ref = errors[p],errors[base]
    gain = float(np.median(ref)-np.median(err))
    ci = group_ci(ref,err,ri)
    report = dict(rooms=room_ids, buildings=sorted(set(areas.tolist())), n=len(ri), gain=gain,
                  rooms95=ci,buildings95=group_ci(ref,err,areas), disp_clipped=float((peak>.06).mean()),
                  by_room={}, subsets={})
    for i,name in enumerate(room_ids):
        keep = ri==i
        report['by_room'][name] = {
            'room_gain':float(np.median(ref[keep])-np.median(err[keep])),
            'without_room_gain':float(np.median(ref[~keep])-np.median(err[~keep]))}
    for m,title in enumerate(['breathing','sway','shift','all']):
        take = kind==m if m<3 else np.ones(len(kind),dtype=bool)
        sub = {k:metrics(e[take],(zone(z[k][take])==zone(y[take])).all(-1)) for k,e in errors.items()}
        for model in ('simple','v6'):
            target = alt[take]
            original,swap = z[model][take],z[model+'_swap'][take]
            change = norm(original-target)-norm(swap-target)
            sub[model].update(toward=float((change>0).mean()),ties=float((change==0).mean()),
                              displacement=float(np.median(norm(original-swap))),
                              donor_advantage=float(np.median(change)))
        report['subsets'][title] = sub
        print(part,title,'median / within 1m', {k:(round(v['median'],3),round(v['within1'],3))
              for k,v in sub.items() if k in (base,p,'roommean','noperson',p+'_swap',p+'_off')},
              'toward/shift',round(sub[p]['toward'],3),round(sub[p]['displacement'],3))
    report['gates'] = dict(gain=gain>=.30,ci=ci[0]>0,swaps=sub[p]['toward']>=.60,
                           no_person=sub[p]['median']<min(sub['noperson']['median'],sub[p+'_off']['median']))
    report['pass']=all(report['gates'].values())
    print(part, gain,ci,report['gates'])
    return report


if __name__=='__main__':
    setup = json.loads((OUT/'split.json').read_text())
    selection = json.loads((OUT/'selection.json').read_text())
    print(selection)
    result = {name:check(name,setup,selection) for name in ('l1','l2')}
    (OUT/'scores.json').write_text(json.dumps(dict(selection=selection,**result),indent=2))

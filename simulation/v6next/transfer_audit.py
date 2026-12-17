"""Independent on-disk checks and ancillary statistics for the two prospective studies."""
from transfer_score import OUT,PARTS,read,norm,metrics
from region_plan import NAMES
from transfer_plan import META
import hashlib
import numpy as np
import json
from pathlib import Path


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def audit():
    m=read('split.json')['rooms']
    allrooms={**m,**read('region/split.json')['rooms']}
    areas=set()
    report={}
    for part,names in {**PARTS,'region':NAMES}.items():
        sources={allrooms[n]['area'] for n in names}
        assert not areas.intersection(sources)
        areas.update(sources)
        for n in names:
            f=allrooms[n]
            ax=np.array(f['axes'])
            assert np.allclose(ax.T@ax,np.eye(2),atol=1e-12) and np.linalg.det(ax)>.9999999
            assert f['area']!='Area_6' and (not n.startswith('proc') or int(n[-2:])<=48)
        report[part]=dict(groups=sorted(sources),rooms=len(names),
            flipped=sum(allrooms[n]['sign']<0 for n in names),
            left=sum(allrooms[n]['left'] for n in names),sites=sum(len(allrooms[n]['keep']) for n in names),
            scans=sum(allrooms[n]['scans'] for n in names))
        print(part,report[part])
    for name,h in read('hashes.json').items():
        assert sha(Path(__file__).with_name(name) if name.endswith('.py') else OUT/name)==h
    for name,h in read('predictions/lock.json').items():
        assert sha((OUT/'models' if name.endswith('.pt') else OUT)/name)==h
    with np.load(OUT/'val.npz') as v:
        for k,value in read('choice.json')['val'].items():
            assert np.isclose(metrics(v['target'],v[k])['median'],value,atol=1e-6)
    for p in ['fresh','repeat','region']:
        names=PARTS[p] if p!='region' else NAMES
        path=OUT/'predictions'/f'{p}.npz' if p!='region' else OUT/'region/outputs.npz'
        with np.load(path) as d:
            assert all(np.isfinite(d[k]).all() for k in d.files)
            y=d['target']
            ri,q=d['rows'][:,:2].astype(int).T
            for i,r in enumerate(names):
                mask=ri==i
                sites=np.array(META[r]['positions_world'])[q[mask]]
                axis=np.array(allrooms[r]['axes'])
                assert np.max(abs(y[mask]@axis.T+allrooms[r]['origin']-sites))<1e-5
                assert set(q[mask])==set(allrooms[r]['keep'])
            if p=='region':
                continue
            report[p]['radius_target']=float(np.median(norm(y)))
            report[p]['radius_estimate']=float(np.median(norm(d['shared'])))
            with np.load(OUT/'axis'/f'{p}.npz') as z:
                assert np.array_equal(z['rows'],d['rows']) and np.allclose(z['base'],d['context'])
                report[p]['axis']={}
                for k in ['base','x','off','swap']:
                    report[p]['axis'][k]=dict(x_absolute_mean=float(abs(y[:,0]-z[k][:,0]).mean()),
                        x_direction=float(((y[:,0]>0)==(z[k][:,0]>0)).mean()),**metrics(y,z[k]))
    ledger=[json.loads(x) for x in (OUT/'gpu.jsonl').read_text().splitlines()]
    assert len(ledger)%2==0
    for a,b in zip(ledger[::2],ledger[1::2]):
        assert a['id']==b['id'] and b['how']=='ok'
    report['gpu_seconds']=round(sum(entry['seconds'] for entry in ledger[1::2]),1)
    assert report['gpu_seconds']<=1200
    report['bundle_sha256']=sha(OUT/'simulation_v6.pt')
    (OUT/'audit.json').write_text(json.dumps(report,indent=2))
    print('Checks passed',report['gpu_seconds'])


if __name__=='__main__':
    audit()

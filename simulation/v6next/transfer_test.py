"""Inference only. Locks all training artifacts before loading any test examples."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import transfer_train as T
from transfer_plan import OUT, PARTS
from transfer_trace import budget


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


@torch.no_grad()
def evaluate(part,choice,bud):
    folder=OUT/'predictions'
    dest=folder/(part+'.npz')
    assert part in ('fresh','repeat') and not dest.exists()
    d=T.dataset(part,bud)
    result=dict(rows=d['rows'],target=d['target'].cpu().numpy(),donor=d['alt'].cpu().numpy())
    pred={}
    heat=[]
    for seed in T.SEEDS:
        ctx=T.load('context',seed)
        c=T.prepare(d,ctx)
        for k in T.KINDS:
            model=T.load(k,seed)
            for key in (['x','swap','off'] if k in (choice['primary'],'only') else ['x']):
                bud.check(8)
                name=k+('_'+key if key!='x' else '')
                pos,p=T.predict(model,d,c,key=key,heat=k==choice['primary'] and key=='x')
                pred.setdefault(name,[]).append(pos.cpu().numpy())
                if p is not None:
                    heat.append(p.cpu().numpy())
                assert torch.isfinite(pos).all()
        print('predicted',part,seed,'remaining',round(bud.left()),flush=True)
    for k,a in pred.items():
        result[k]=np.mean(a,axis=0)
        result[k+'_seeds']=np.stack(a)
    assert len(heat)==len(T.SEEDS)
    distribution=np.mean(heat,0)
    assert np.allclose(distribution.sum(1),1,atol=1e-5)
    assert np.allclose(distribution@T.M.centres().numpy(),result[choice['primary']],atol=2e-5)
    result['heat']=distribution.astype('float16')
    result['maps']=d['maps'].cpu().numpy().astype('uint8')
    result['poses']=d['poses'].cpu().numpy()
    np.savez_compressed(dest,**result)


if __name__=='__main__':
    choice=json.loads((OUT/'choice.json').read_text())
    assert choice['primary']==min(T.KINDS[4:],key=choice['val'].get)
    assert choice['baseline']==min(T.KINDS[:3],key=choice['val'].get)
    for p,h in json.loads((OUT/'hashes.json').read_text()).items():
        f=OUT/p if p.endswith(('.md','.json')) else Path(__file__).with_name(p)
        assert sha(f)==h
    for k in T.KINDS:
        for seed in T.SEEDS:
            ck=T.CK/f'{k}_{seed}'
            v=torch.load(ck.with_suffix('.pt'),map_location='cpu',weights_only=True)
            assert v['median']==min(r['median'] for r in json.loads(ck.with_suffix('.json').read_text()))
    output=OUT/'predictions'
    output.mkdir(exist_ok=True)
    snap={p.name:sha(p) for p in [*sorted(T.CK.glob('*.pt')),OUT/'choice.json',OUT/'val.npz']}
    lock=output/'lock.json'
    if lock.exists():
        assert snap==json.loads(lock.read_text())
    else:
        T.save(lock,snap)
    with budget().Budget('transfer locked inference',100) as b:
        b.watchdog()
        for part in ['fresh','repeat']:
            if not (output/(part+'.npz')).exists():
                evaluate(part,choice,b)
                torch.cuda.empty_cache()

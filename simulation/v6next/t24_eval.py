"""Locked evaluation. All methods use the same walks and observation windows."""
from pathlib import Path
import hashlib,sys
from unittest.mock import patch
import numpy as np
import torch
from t24_fit import t,tf,BASE,OUT,truth,registered,predict,quality,load,save,old
from t24_policy import pack,apply
from t17_eval import measure,stat,compare
from t19_fit import s

def lock():
    root=Path(__file__).parents[2]
    files=[Path(__file__).with_name('t24_'+a+'.py') for a in ('views','fit','policy','data','eval')]
    files+=[root/'models/human_feasibility.py',root/'slam/robot_rx_interactive.py']
    files+=[Path(__file__).with_name(k+'.py') for k in ('t23_data','t23_features','t19_fit','t14_fit')]
    files+=[OUT/k for k in ('weights.pt','choice.json','PLAN.md')]
    files+=[tf.m.OUT/k for k in ('weights.pt','choice.json')]
    files+=[tf.OUT/k for k in ('train.json','val.json')]
    return {p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}

def methods(ids,raw,scan):
    cfg=t.w.read(OUT/'choice.json')
    states=load(OUT/'weights.pt')
    p=predict(states,scan)
    r=predict(states,scan,True)
    picks={'T19':ids}
    for k in ('rank','replace','radial'):
        picks[k]=apply(ids,raw,r if k=='radial' else p,cfg[k]['policy'])
    picks['T24']=picks[cfg['primary']]
    assert torch.equal(picks['rank'].sort(1).values,ids.sort(1).values)
    return picks,p,r

def preflight():
    assert not (OUT/'lock.json').exists()
    scan,w,items=old('val')
    y,ids,raw,kind=pack(items)
    picks,_,_=methods(ids,raw,scan.repeat_interleave(8,0))
    from t24_policy import summary
    choice=t.w.read(OUT/'choice.json')
    assert summary(picks['T24'],y,w.repeat_interleave(8,0).bool(),kind)==choice[choice['primary']]['scores']
    # Confirm the cached scan path and full precision inference on the first validation trip.
    a=torch.load(tf.FEAT/(t.w.read(tf.OUT/'val.json')[0]['name']+'.pt'),map_location='cpu',weights_only=False)
    z=a['z']['moving_causal']
    direct=tf.t19(z)
    assert torch.equal(ids[:8],direct['T19'])
    assert torch.equal(raw[:,:8],direct['raw19'].half().float())
    print('Validation replay passed',choice['primary'],choice[choice['primary']]['eligible'])
    save('lock.json',lock())

def record(picks,y,labels):
    rows={}
    for name,idx in picks.items():
        dis=(t.GRID[idx]-y[:,None]).norm(dim=-1).numpy()
        inside,valid=[x.gather(1,idx).numpy() for x in labels.unbind(1)]
        metrics=measure(dis,valid,valid)
        del metrics['connected']
        metrics.update(outside=~inside[:,0],first_valid=valid[:,0],within3=dis[:,0]<3,
                       radius=t.GRID[idx[:,0]].norm(dim=1).numpy())
        rows[name]=metrics
    return rows

def assess(rows):
    n=len(rows['T19']['p90'])//8
    ix=(np.random.default_rng(2424).integers(n,size=(5000,n,1))*8+np.arange(8)).reshape(5000,-1)
    scores={a:{k:float(stat(k,v)) for k,v in b.items()} for a,b in rows.items()}
    def delta(a,b):
        return {k:compare(v,rows[b][k],ix,k) for k,v in rows[a].items()}
    diffs={k:delta(k,'T19') for k in rows if k!='T19'}
    for k in ('radial','swap','map'):diffs['T24-'+k]=delta('T24',k)
    d=diffs['T24']
    passed=(d['p90'][0]<=-.3 and d['over6'][0]<=-.03 and max(d['p90'][2],d['over6'][2])<0 and d['median'][0]<=0
        and all(d[k][0]>=0 for k in ('within1','first','any3','clear_hit','valid')))
    return dict(scores=scores,delta=diffs,passed=bool(passed))

@torch.no_grad()
def run(part):
    assert part in ('test','matched') and lock()==t.w.read(OUT/'lock.json')
    assert not (OUT/(part+'_report.json')).exists()
    manifest=t.w.read(OUT/(part+'.json'))
    with patch.object(s,'OUT',OUT),patch.object(s,'BASE',BASE):
        z=s.data(part)
    blind=s.blind(z)
    assert not set(blind)&{'target','ok','connected'}
    scan=registered(blind['scan'],blind['tx'][:,-1:]-blind['tx'])
    assert torch.equal(scan[::8].repeat_interleave(8,0),scan)
    ref=tf.t19(blind)
    picks,p,r=methods(ref['T19'],ref['raw19'].half().float(),scan)
    picks['T21']=ref['T21']
    picks['map']=ref['T14map']
    swapped=dict(blind)
    perm=[]
    for i,row in enumerate(manifest):
        j=torch.arange(8)
        perm.append(8*i+(j^1 if part=='matched' else j.roll(2)))
    for k in ('radio','feat'):swapped[k]=blind[k][torch.cat(perm)]
    control=tf.t19(swapped)
    picks['swap']=methods(control['T19'],control['raw19'].half().float(),scan)[0]['T24']
    # Only after inference, recover truth for diagnostics.
    y=z['target'][:,-1]
    labels=[];offset=[]
    for row in manifest:
        with np.load(BASE/(row['name']+'.npz')) as b:
            labels.append(truth(b['origin'],b['res'],b['clear'],b['s']))
            offset.append(b['s']-b['origin']-row['size']/2)
    labels=torch.tensor(np.stack(labels)).repeat_interleave(8,0)
    assert torch.equal(labels[:,1],z['ok'])
    rows=record(picks,y,labels)
    report=assess(rows)
    size=np.repeat([a['size'] for a in manifest],8)
    report.update(n=len(y),changes=int((picks['T19'][:,0]!=picks['T24'][:,0]).sum()),
                  scan=quality(p[::8],labels[::8].float()),range_only=quality(r[::8],labels[::8].float()))
    report['sizes']={str(v):{a:{k:float(stat(k,x[size==v])) for k,x in b.items()} for a,b in rows.items()} for v in np.unique(size)}
    np.savez_compressed(OUT/(part+'_predictions.npz'),target=y.numpy(),labels=labels.numpy(),scan=p.numpy(),radial_prob=r.numpy(),
        size=size,offset=np.array(offset),**{a+'_ids':v.numpy() for a,v in picks.items()})
    save(part+'_report.json',report)
    print(part,report['passed'],report['changes'],report['scores']['T24'],flush=True)

if __name__=='__main__':
    torch.set_num_threads(3)
    if sys.argv[1]=='lock':preflight()
    else:run(sys.argv[1])

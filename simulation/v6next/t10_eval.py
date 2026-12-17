"""Lock on validation. Save one evaluation across independent procedural buildings."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import torch
import t10_model as t
from t10_model import s, OUT,OLD,w
from t10_data import check

def fingerprint():
    paths=list(OUT.glob('*.pt'))+[OUT/f for f in ('PLAN.md','train.json','map.json','val.json')]
    paths+=list(Path(__file__).parent.glob('t10*.py'))
    paths.extend(OLD/f for f in w.read(OLD/'lock.json')['files'] if f.endswith('.pt'))
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

def save(name,r):
    path=OUT/(name+'.json')
    if name in ('validation','lock') and path.exists():
        assert path.read_bytes()==(OUT/'local'/path.name).read_bytes() and not (OUT/'test.json').exists()
        path.write_text(json.dumps(r,indent=2,default=float,allow_nan=False))
    else:
        with path.open('x') as o:json.dump(r,o,indent=2,default=float,allow_nan=False)

def metrics(y,ok,picks):
    dist=np.linalg.norm(s.XY[picks]-y[:,None],axis=2)
    clear=np.take_along_axis(ok,picks,axis=1)>.5
    return dict(first=(dist[:,0]<2),any=(dist.min(1)<2),valid=clear.mean(1),
                first_clear=clear[:,0],valid_hit=((dist<2)&clear).any(1),
                median=dist[:,0],p90=dist[:,0],severe=dist[:,0]>6.)
def stat(k,z,side):
    if k=='median':return np.median(z,axis=-1)
    if k=='p90':return np.percentile(z,90,axis=-1)
    if k in ('first','any','valid_hit'):
        return .5*((z*side).sum(-1)/side.sum(-1)+(z*~side).sum(-1)/(~side).sum(-1))
    return z.mean(-1)

def run(test):
    check()
    if test:
        lock=w.read(OUT/'lock.json')
        assert fingerprint()==lock['files'] and not (OUT/'results.json').exists()
    else:
        assert not (OUT/'test.json').exists()
    data=t.features('test' if test else 'val')
    y=data['y'].numpy();side=y[:,1]>0
    ok=data['ok'].numpy()
    prop,_=t.setup()
    risk=t.load('tail');gate=t.ensemble('gate')
    pred={}
    def score(key,valid,penalty,which='gate',shift=0):
        ix,trust=t.predict(prop,risk,data,gate,valid,penalty,which,shift)
        pred[key]=ix.numpy()
        return trust.numpy().flatten()
    def values(key):return metrics(y,ok,pred[key])
    def summary(key):return {k:stat(k,z,side) for k,z in values(key).items()}
    trust=score('T9',0,0,'t9')
    if not test:
        results={'T9':summary('T9')}
        choices=[]
        for v in (.45,.5,.55,.6,.65,.7):
            for p in (.5,1.,1.5,2.,2.5):
                key=f'v{v}_p{p}'
                score(key,v,p)
                m=summary(key)
                results[key]=m
                # Prioritize successful, physically clear coverage and fewer large misses.
                utility=m['first']+m['any']+m['valid_hit']+.6*m['valid']-.09*m['p90']-.1*m['median']-.3*m['severe']
                base=results['T9']
                violation=sum(max(0.,base[k]-.03-m[k]) for k in ['first','any'])
                choices.append((utility-12*violation-5*max(0.,base['valid']+.05-m['valid']),key,v,p))
        _,key,v,p=max(choices)
        print('T9',results['T9'],key,results[key],flush=True)
        save('validation',results)
        save('lock',dict(valid=v,penalty=p,files=fingerprint()))
        return
    v=lock['valid'];p=lock['penalty']
    for name,which in [('T10','gate'),('scan','scan'),('full','full')]:score(name,v,p,which)
    for k in range(1,10):score('shuffle'+str(k),v,p,shift=k)
    score('no_tail',v,0)
    score('gate_only',0,0)
    pred['gate_only']=s.decode(prop,data['base']+data['delta']*torch.tensor(trust[:,None]),data['old'],.2).numpy()
    assert len(y)==480
    np.savez_compressed(OUT/'predictions.npz',**pred,y=y,ok=ok,trust=trust,zero=data['zero'].numpy(),
                        tx=data['tx'].numpy(),delta=data['delta'].numpy(),base=data['base'].numpy(),feat=data['feat'].numpy())
    out={k:summary(k) for k in pred if not k.startswith('shuffle')}
    out['shuffle']={key:np.mean([summary('shuffle'+str(i))[key] for i in range(1,10)]) for key in out['T10']}
    keys=['T9','scan','full','no_tail','gate_only']
    diff={k:{} for k in keys}
    # Use identical draws for each method. Process in blocks to limit memory.
    ix=np.random.default_rng(653).integers(0,24,size=(10000,24))
    ix=(ix[:,:,None]*20+np.arange(20)).reshape(len(ix),-1)
    if min(side[ix].sum(1))==0 or max(side[ix].sum(1))==480:raise RuntimeError('side absent')
    for k in keys:
        for field,z in values(k).items():
            a=values('T10')[field]
            q=np.concatenate([stat(field,a[i],side[i])-stat(field,z[i],side[i]) for i in np.array_split(ix,25)])
            diff[k][field]=[out['T10'][field]-out[k][field],*np.percentile(q,[2.5,97.5])]
    save('results',dict(methods=out,paired=diff,trust_quantiles=np.percentile(trust,[10,50,90]).tolist()))
    print(json.dumps(out,default=float))
    for k in ('T9','full'):print(k,diff[k])

if __name__=='__main__':
    torch.set_num_threads(3)
    run(sys.argv[1]=='test')

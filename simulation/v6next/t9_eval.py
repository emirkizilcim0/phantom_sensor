"""Select on validation, seal the configuration, then evaluate new buildings once."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
import t9_fusion as f
from t9_data import BASE,OUT,w,ROOT
import t9_search as s

def fingerprint():
    files=[OUT/(x+'.json') for x in ('map','train','val')]+[OUT/'PLAN.md']
    files+=list(OUT.glob('*.pt'))+list(Path(__file__).parent.glob('t9_*.py'))
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}

def balanced(hit,side):
    return .5*(hit[side].mean()+hit[~side].mean())

def reduce_error(picks,y):
    return (s.G[picks]-y[:,None]).norm(dim=-1).numpy()

def metrics(d,y,ok,picks):
    side=y[:,1].numpy()>0
    first=d[:,0]
    return dict(first=balanced(first<2,side),first_1=balanced(first<1,side),
                coverage=balanced(d.min(1)<2,side),first_hits=int((first<2).sum()),
                covered=int((d.min(1)<2).sum()),median=np.median(first),p90=np.percentile(first,90),
                valid=ok.gather(1,picks).mean().item(),valid_first=ok.gather(1,picks)[:,0].mean().item())

def expand(x):return x.repeat_interleave(20,dim=0)

class Evaluation:
    def __init__(self,part):
        self.part=part
        self.nets=s.load('cpu')
        m,y,_,stand,tx=s.dataset([part],'cpu')
        self.img=m
        self.ok=expand(stand)
        self.logp,self.stand=map(expand,s.encode(self.nets,m))
        c,empty,t,self.y=f.radio(part,'cpu')
        self.tx=t.repeat_interleave(10,dim=0)
        self.y=self.y.flatten(0,1)
        assert torch.equal(tx.flatten(0,1),t)
        assert torch.equal(y.repeat_interleave(2,dim=0).flatten(0,1),self.y)
        self.dist=(self.tx-self.y).norm(dim=-1).numpy()
        self.group=np.arange(len(self.y))//20
        self.gen=4901 if part=='val' else 81051
        self.x,self.empty=[f.observed(c,empty,torch.Generator().manual_seed(self.gen),v).flatten(0,1) for v in (False,True)]
        self.zero=((c-empty[:,:,None,:]).abs().amax((-2,-1))==0).flatten().numpy()
        self.baselines={'legacy':expand(s.old(m)),'scan':self.pick(0)}
    def pick(self,delta):
        return s.decode(self.nets,self.logp+delta,self.stand,.2)
    def describe(self,picks):
        return metrics(reduce_error(picks,self.y),self.y,self.ok,picks)
    def scores(self,variant,step,no_person=False):
        nets=f.load(variant,step,'cpu')
        a,b=zip(*(f.adjustment(nets,u,t,variant=='context') for u,t in
                  zip((self.empty if no_person else self.x).split(48),self.tx.split(48))))
        return torch.cat(a),torch.cat(b).numpy()

def save(name,o):
    path=OUT/(name+'.json')
    with path.open('x') as file:json.dump(o,file,indent=2,default=float,allow_nan=False)

def threshold(d,score):
    valid=np.abs(d-3.5)>=.3
    labels=d[valid]<3.5
    a=score[valid]
    return float(max(np.quantile(a,np.arange(.1,.91,.05)),key=lambda v:balanced((a>v)==labels,labels)))

def validate():
    assert not (OUT/'lock.json').exists() and not (OUT/'test.json').exists()
    e=Evaluation('val')
    res={k:e.describe(v) for k,v in e.baselines.items()}
    selected={}
    for v in ('near','plain','context'):
        # Select step and temperature by validation endpoint negative log likelihood.
        choices=[]
        for step in (250,450,700):
            a,b=e.scores(v,step)
            for gain in (.5,1.,1.5,2.):
                q=e.pick(a*gain)
                score=e.describe(q)
                target=torch.cdist(e.y,s.G).argmin(1)
                nll=torch.nn.functional.cross_entropy(e.logp+gain*a,target).item()
                score['nll']=nll
                key=f'{v}_{step}_{gain}'
                res[key]=score
                choices.append((nll,step,gain,key,b))
        _,step,gain,key,b=min(choices,key=lambda z:z[0])
        selected[v]=dict(step=step,gain=gain)
        if v=='near':selected['threshold']=threshold(e.dist,b)
        print(key,res[key])
    print('baselines',res['scan'],res['legacy'])
    save('validation',res)
    save('lock',dict(files=fingerprint(),settings=selected))
    print('Locked',selected)

def bootstrap(group):
    n=group.max()+1
    rng=np.random.default_rng(922)
    return rng.multinomial(n,np.ones(n)/n,size=10000)[:,group].astype(float)

def interval(w,z,side):
    # Complete buildings including both transmitter placements are resampled.
    xa=w[:,side];xb=w[:,~side]
    assert xa.sum(1).min()>0 and xb.sum(1).min()>0
    means=.5*((xa@z[side])/xa.sum(1)+(xb@z[~side])/xb.sum(1))
    return dict(gain=balanced(z,side),ci=np.percentile(means,[2.5,97.5]).tolist())

def evaluate():
    lock=w.read(OUT/'lock.json')
    assert fingerprint()==lock['files']
    assert not (OUT/'test_results.json').exists()
    settings=lock['settings']
    e=Evaluation('test')
    picks=dict(e.baselines)
    aux={}
    for v in ('near','plain','context','empty'):
        key='near' if v=='empty' else v
        cfg=settings[key]
        a,b=e.scores(key,cfg['step'],v=='empty')
        d=a*cfg['gain']
        picks[v]=e.pick(d)
        if v=='near':
            near=b
            aux['delta']=d.numpy()
            aux['scan_logits']=e.logp.numpy()
            # All nine non-zero circular shifts, each possible foreign donor once.
            for shift in range(1,10):
                picks['shuffle'+str(shift)]=e.pick(d.view(-1,10,len(s.G)).roll(shift,1).flatten(0,1))
    desc={k:e.describe(v) for k,v in picks.items()}
    dist={k:reduce_error(q,e.y) for k,q in picks.items()}
    summary={k:v for k,v in desc.items() if not k.startswith('shuffle')}
    summary['shuffle']={k:np.mean([desc['shuffle'+str(i)][k] for i in range(1,10)]) for k in desc['near']}
    side=e.y[:,1].numpy()>0
    clusters=bootstrap(e.group)
    comparison={}
    for metric in ('first','coverage'):
        values={k:((d[:,0] if metric=='first' else d.min(1))<2).astype(float) for k,d in dist.items()}
        values['shuffle']=np.mean([values['shuffle'+str(i)] for i in range(1,10)],axis=0)
        for k in ('legacy','scan','context','plain','empty','shuffle'):
            comparison[metric+'_vs_'+k]=interval(clusters,values['near']-values[k],side)
        comparison[metric+'_scan_vs_legacy']=interval(clusters,values['scan']-values['legacy'],side)
    # Threshold and model fixed at validation. Boundary excluded only for this classification.
    valid=np.abs(e.dist-3.5)>=.3
    true=e.dist[valid]<3.5
    guess=near[valid]>settings['threshold']
    bal=interval(clusters[:,valid],(guess==true).astype(float),true)
    bal.update(auc=roc_auc_score(true,near[valid]),n=int(valid.sum()),near_recall=guess[true].mean(),
               far_recall=(~guess[~true]).mean())
    bal['balanced']=bal.pop('gain')
    subgroup={}
    for key,mask in [('near',e.dist<=3.2),('far',e.dist>=3.8),('tx0',np.arange(len(side))%20<10),
                     ('tx1',np.arange(len(side))%20>=10),('unchanged',e.zero)]:
        if not mask.any():continue
        subgroup[key]=dict(n=int(mask.sum()),rates={k:[float((d[mask,0]<2).mean()),float((d[mask].min(1)<2).mean())]
                       for k,d in dist.items() if not k.startswith('shuffle')})
    def passed(key):
        s0=comparison[key]
        return s0['gain']>=.05 and s0['ci'][0]>0
    results=dict(models=summary,comparison=comparison,near_far=bal,subgroups=subgroup,
                 buildings=len(e.img),walks=len(side)//2,observations=len(side),
                 radio_pass=all(passed('first_vs_'+k) for k in ('legacy','scan','context','shuffle')),
                 proposal_pass=passed('coverage_scan_vs_legacy'),fusion_coverage_pass=passed('coverage_vs_legacy'))
    np.savez_compressed(OUT/'predictions.npz',**{k:v.numpy() for k,v in picks.items()},
                        **aux,near_logit=near,y=e.y.numpy(),tx=e.tx.numpy(),building=e.group,standing=e.ok.numpy(),
                        scan_image=e.img.numpy(),unchanged=e.zero)
    save('test_results',results)
    print(json.dumps(results,default=float,indent=1))

if __name__=='__main__':
    torch.set_num_threads(4)
    if sys.argv[1]=='validate':validate()
    elif sys.argv[1]=='test':evaluate()

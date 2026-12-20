"""Evaluate conditional localization, alerts and gated search on identical observations."""
import json,sys
import numpy as np
import torch
import t11_train as tr
from t11_train import OUT,ts,ws,w,check
from models.funnel import contains

def metrics_bal(z,side):
    return .5*(z[side].mean()+z[~side].mean())

@torch.no_grad()
def run(part):
    check()
    test=part=='test'
    if test:
        assert tr.hashes()==w.read(OUT/'lock.json')
        assert not (OUT/'test_results.json').exists()
    else:assert not (OUT/'test.json').exists()
    a=tr.features(part)
    nets,th=ts.load_models()
    decode=ts.load_decoder()
    pos=a['occupied'];blocked=a['blocked']
    y=a['y'][pos,-1].numpy();side=y[:,1]>0
    n=len(y);B=n//20
    ix=np.random.default_rng(4301).integers(B,size=(5000,B))
    sample=(ix[:,:,None]*20+np.arange(20)).reshape(len(ix),-1)
    def paired(z):
        l=side[sample]
        values=.5*((z[sample]*l).sum(1)/l.sum(1)+(z[sample]*(~l)).sum(1)/(~l).sum(1))
        return [metrics_bal(z,side),*np.percentile(values,[2.5,97.5])]
    def predict(method,shift=0):
        x=a['feat'];radio=a['delta']
        if shift:
            def perm(u):return u.view(-1,10,*u.shape[1:]).roll(shift,1).reshape_as(u)
            x,radio=perm(x),perm(radio)
        if method in ('t10','scan'):
            p=a['legacy'];threshold=.5
            adj=radio[:,-1] if method=='t10' else torch.zeros_like(radio[:,-1])
        else:
            length=1 if method=='last' else 3
            raw,d=ts.temporal(nets,x[:,-length:],radio[:,-length:],a['tx'])
            p=raw[:,-1].sigmoid();threshold=th[length-1]
            adj=d[:,-1]
        picks,heat=decode(a['base'][pos]+adj[pos],a['valid'][pos])
        alert=(p>=threshold)&(~blocked)
        clear=a['ok'][pos].gather(1,picks).numpy()
        return picks.numpy(),heat.numpy(),alert[pos].numpy(),alert[~pos].numpy(),p.numpy(),clear

    results={};out=dict(y=y,side=side,occupied=pos.numpy(),blocked=blocked.numpy())
    values={}
    for method in ['t10','scan','temporal','last']+['shuffle'+str(i) for i in range(1,10)]:
        picks,heat,alert,false,score,clear=predict(method,int(method[-1]) if method.startswith('shuffle') else 0)
        centres=ws.XY[picks]
        d=np.linalg.norm(centres-y[:,None],axis=2)
        first=(d[:,0]<2).astype(float);anyhit=(d.min(1)<2).astype(float)
        row=dict(first=metrics_bal(first,side),any=metrics_bal(anyhit,side),median=np.median(d[:,0]),
                 p90=np.percentile(d[:,0],90),clear=clear.mean(),recall=alert.mean(),fpr=false.mean(),
                 joint=metrics_bal(alert*anyhit,side),joint_first=metrics_bal(alert*first,side))
        out[method]=picks
        values[method]=dict(first=first,any=anyhit,joint=alert*anyhit,joint_first=alert*first)
        if not method.startswith('shuffle'):
            funnels=[ws.sector(h,p[0]) for h,p in zip(heat,centres)]
            ok=np.array([contains(f,np.zeros(2),target) for f,target in zip(funnels,y)])
            area=np.array([np.deg2rad(f['width_deg'])*.5*(f['far']**2-f['near']**2) for f in funnels])
            row.update(inside=ok.mean(),area=area.mean(),joint_sector=(ok&alert).mean())
            out[method+'_scores']=score;out[method+'_alert']=alert;out[method+'_empty_alert']=false
            out[method+'_area']=area;out[method+'_inside']=ok
            values[method].update(recall=alert.astype(float),fpr=false.astype(float))
        results[method]=row
    shuffled=[results.pop('shuffle'+str(i)) for i in range(1,10)]
    results['shuffle']={k:np.mean([row[k] for row in shuffled]) for k in shuffled[0] if k in ('first','any','median','p90','clear')}
    values['shuffle']={k:np.mean([values['shuffle'+str(i)][k] for i in range(1,10)],0) for k in ['first','any']}
    comp={}
    for ref in ('t10','last','scan','shuffle'):
        comp[ref]={}
        for k,v in values[ref].items():
            change=values['temporal'][k]-v
            if k in ('recall','fpr'):
                comp[ref][k]=[change.mean(),*np.percentile(change[sample].mean(1),[2.5,97.5])]
            else:comp[ref][k]=paired(change)
    success=all(comp[k]['first'][0]>=.05 and comp[k]['first'][1]>0 for k in ['t10','last'])
    report=dict(results=results,temporal_minus=comp,passed=success,buildings=B,walks=n//2,thresholds=th,
                guard_occupied=int(blocked[pos].sum()),guard_empty=int(blocked[~pos].sum()))
    np.savez_compressed(OUT/f'{part}_predictions.npz',**out)
    w.save(OUT/f'{part}_results.json',json.loads(json.dumps(report,default=float,allow_nan=False)))
    print('PASS',success,'v T10',comp['t10']['first'],'v last',comp['last']['first'])
    for ref in ('t10','temporal','last','scan','shuffle'):
        print(ref,{k:round(float(v),3) for k,v in results[ref].items()})
    if not test:w.save(OUT/'lock.json',tr.hashes())

if __name__=='__main__':
    torch.set_num_threads(3)
    run(sys.argv[1])

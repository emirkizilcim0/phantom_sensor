"""Locked T17 comparison. T16 alone can read the optional extended window."""
import numpy as np
import torch
from unittest.mock import patch
from t14_eval import sectors,auc
import t17_fit as s
from t17_fit import u,f,t,OUT,BASE,N

def load(path):return torch.load(path,map_location='cpu',weights_only=True)

def measure(d,valid,connected):
    return dict(first=d[:,0]<2,within1=d[:,0]<1,any3=d.min(1)<2,median=d[:,0],p90=d[:,0],
                over6=d[:,0]>6,valid=valid.mean(1),connected=connected.mean(1),
                clear_hit=((d<2)&valid).any(1))

def stat(k,x):
    if k=='p90':return np.percentile(x,90,axis=-1)
    if k=='median':return np.median(x,axis=-1)
    return x.mean(-1)

def compare(a,b,ix,k):
    v=stat(k,a[ix])-stat(k,b[ix])
    return [float(stat(k,a)-stat(k,b)),*np.percentile(v,[2.5,97.5]).tolist()]

def fourth(part):
    with patch.object(u,'OUT',OUT),patch.object(u,'BASE',BASE),patch.object(f,'OUT',OUT),patch.object(f,'BASE',BASE):
        return u.observations(part)[1:]

@torch.no_grad()
def assess(z,states,cfg,extra):
    dec=t.ts.load_decoder()
    blind=s.blind(z)
    x,w,pairs=s.inputs(blind)
    def update(x,w,pairs):
        return s.resolve(s.ensemble(states,x),dec,w,pairs['T14'],cfg)
    idx,p,risk=update(x,w,pairs)
    pairs['T17']=(idx,p)
    pairs['map']=f.expert(blind,'map')[0]
    donor=dict(blind)
    for k in ('radio','feat'):
        v=blind[k]
        donor[k]=v.reshape(-1,N,3,v.shape[-1]).roll(1,1).reshape_as(v)
    pairs['shuffled']=update(*s.inputs(donor))[:2]
    # T16 policy: use the fourth observation only if the original frozen warning fires.
    r,h,end=extra
    oldstates=load(u.OUT/'update.pt')
    oldcfg=t.w.read(u.OUT/'decision.json')
    for name,rd,ft in [('T16_replay',z['radio'][:,-1],z['feat'][:,-1]),('T16',r,h)]:
        a,b,c=u.features(blind,rd,ft)
        assert torch.equal(b,pairs['T14'][0])
        if oldcfg['selected']=='learned':
            c=u.choose(u.predict(oldstates,a),dec,oldcfg['config'])
        pairs[name]=(torch.where(w[:,None],c,b),None)
    y=z['target'][:,-1].numpy()
    warn=w.numpy()
    risk=risk.numpy()
    group=np.searchsorted(cfg['bins'],risk,side='right')
    cells=np.floor(y/.6+12).astype(int)
    assert ((cells>=0)&(cells<24)).all()
    flat=cells[:,1]*24+cells[:,0]
    orig,sector=sectors(pairs['T12'][1],pairs['T12'][0],y)
    budget=np.floor(orig*np.array([.45,.58,.70,.88])[group]/.36)
    ix=(np.random.default_rng(1700).integers(len(y)//N,size=(5000,len(y)//N,1))*N+np.arange(N)).reshape(5000,-1)
    rows={};arrays=dict(initial=y,end=end.numpy(),warn=warn,risk=risk,group=group,budget=budget,sector=sector,area=orig)
    for name,(picks,heat) in pairs.items():
        assert torch.all(picks.sort(1).values.diff(dim=1)>0)
        point=t.XY[picks.numpy()]
        target=np.where(warn[:,None],end.numpy(),y) if name=='T16' else y
        dist=np.linalg.norm(point-target[:,None],axis=-1)
        valid=z['ok'].gather(1,picks).numpy()
        conn=z['connected'].gather(1,picks).numpy()
        rows[name]=measure(dist,valid,conn)
        arrays.update({name+'_ids':picks.numpy(),name+'_d':dist,name+'_valid':valid})
        if heat is not None:
            rank=heat.argsort(descending=True).argsort().numpy()
            rows[name]['adaptive']=rank[np.arange(len(flat)),flat]<budget
            rows[name]['fixed']=rank[np.arange(len(flat)),flat]<np.floor(orig*.65/.36)
            arrays[name+'_heat']=heat.numpy()
            arrays[name+'_adaptive']=rows[name]['adaptive']
    def summary(mask):
        return {n:{k:stat(k,v[mask]) for k,v in a.items()} for n,a in rows.items()}
    main=rows['T17']
    delta={n:{k:compare(main[k],v,ix,k) for k,v in a.items()} for n,a in rows.items() if n!='T17'}
    ref=delta['T14']
    vs=compare(main['adaptive'],sector,ix,'adaptive')
    area=budget.mean()*.36
    narrowed,hit=sectors(p,idx,y,True)
    report=dict(buildings=len(y)//N,n=len(y),warnings=int(warn.sum()),scores=summary(np.ones(len(y),bool)),
       flagged=summary(warn),differences=delta,risk_auc=auc(risk,main['over6']),
       by_risk=[dict(n=int((group==g).sum()),over6=main['over6'][group==g].mean(),area=budget[group==g].mean()*.36,
                    coverage=main['adaptive'][group==g].mean()) for g in range(4)],
       sector_area=orig.mean(),sector_hit=sector.mean(),area=area,vs_sector=vs,
       narrower_sector_area=narrowed.mean(),narrower_sector_hit=hit.mean(),
       localization=bool(ref['p90'][0]<=-.30 and ref['p90'][2]<0 and ref['over6'][0]<0 and
                         min(ref['first'][0],ref['any3'][0])>=-.02),
       physical=bool(ref['valid'][1]>0 and ref['clear_hit'][0]>=-.02),
       adaptive=bool(area<=.75*orig.mean() and vs[1]>-.03 and ref['adaptive'][1]>0))
    return report,arrays

if __name__=='__main__':
    torch.set_num_threads(3)
    s.verify()
    assert s.lock()==t.w.read(OUT/'lock.json')
    assert not (OUT/'test_report.json').exists()
    report,a=assess(s.data('test'),load(OUT/'models.pt'),t.w.read(OUT/'choice.json'),fourth('test'))
    np.savez_compressed(OUT/'test_predictions.npz',**a)
    s.save('test_report.json',report)
    print(report['scores']['T17'],report['localization'],report['physical'],report['adaptive'])

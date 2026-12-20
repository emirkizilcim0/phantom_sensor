"""Transfer 21 locked tests, every walk scored, paired building resampling."""
import sys
import numpy as np
import torch
import t21_fit as c
from t21_fit import m,t,s,load,OUT,probabilities,features,reorder,save
from t17_eval import stat,measure,compare,auc
from t19_eval import directional

def donor(z,name):
    out=dict(z)
    j=torch.arange(len(z['tx']))
    if name=='partner':j=j^1
    else:j=j.reshape(-1,8).roll(2,1).flatten()
    sl={'early':slice(0,2),'final':slice(2,3)}.get(name,slice(None))
    for k in ('feat','radio'):
        v=z[k].clone()
        v[:,sl]=z[k][j,sl]
        out[k]=v
    return out

@torch.no_grad()
def inference(blind,part):
    states=load(OUT/'weights.pt')
    cfg=t.w.read(OUT/'choice.json')['policy']
    methods={};conf={}
    keys=['full','all','early','final']
    if part=='matched':keys.append('partner')
    for k in keys:
        z=blind if k=='full' else donor(blind,k)
        x,_,experts=s.inputs(z)
        ids,h=features(x)
        prob=probabilities(states,h)
        pick=reorder(ids,prob,cfg)
        assert torch.equal(ids.sort(1).values,pick.sort(1).values)
        assert (pick.sort(1).values.diff(dim=1)>0).all()
        if k=='full':
            methods['map']=s.f.expert(z,'map')[0][0]
            methods['T14']=experts['T14'][0]
        methods['T19_'+k]=ids
        methods['T21_'+k]=pick
        conf[k]=prob
    return methods,conf

def calibration(score,truth):
    order=score.argsort()
    groups=np.array_split(order,4)
    return dict(auc=auc(score,truth),brier=float(((score-truth)**2).mean()),rate=truth.mean(),
                forecast=score.mean(),quartiles=[[score[g].mean(),truth[g].mean()] for g in groups])

def check():
    assert not (OUT/'lock.json').exists()
    z=c.data('val')
    b=s.blind(z)
    assert set(b)==set(t.KEYS)|{'scan'}
    full,conf=inference(b,'val')
    original=np.load(OUT/'val_predictions.npz')
    assert np.array_equal(full['T19_full'].numpy(),original['ids'])
    assert np.allclose(conf['full'].numpy(),original['confidence'],atol=1e-5)
    import t19_eval as old
    prev,_=old.inference(b,load(m.OUT/'weights.pt'),t.w.read(m.OUT/'choice.json'))
    assert torch.equal(prev['T19'],full['T19_full'])
    for key in ('radio','feat'):
        assert torch.equal(donor(b,'early')[key][:,-1],b[key][:,-1])
        assert torch.equal(donor(b,'final')[key][:,:2],b[key][:,:2])
    fake=torch.zeros(3,3,6)
    fake[torch.arange(3),torch.arange(3),1]=1
    ids=torch.arange(9).reshape(3,3)
    picks=reorder(ids,fake,(1.,0.,0.))
    assert torch.equal(picks[:,0],ids.diagonal()) and torch.equal(picks.sort(1).values,ids)
    save('lock.json',c.lock())
    print('Original replay, shuffle timing, validation replay and order invariants passed.')

def run(part):
    assert c.lock()==t.w.read(OUT/'lock.json')
    assert part in ('test','matched') and not (OUT/(part+'_report.json')).exists()
    z=c.data(part)
    methods,conf=inference(s.blind(z),part)
    y=z['target'][:,-1]
    if part=='matched':
        for v in [y,y-z['tx'][:,-1]]:
            assert (v.norm(dim=1).diff()[::2].abs()<=.50001).all()
        assert ((y[::2]*y[1::2]).sum(1)<=1e-5).all()
    n=len(y)//8
    ix=(np.random.default_rng(2121).integers(n,size=(5000,n,1))*8+np.arange(8)).reshape(5000,-1)
    arr={'target':y.numpy(),'tx':z['tx'].numpy()}
    rows={};scores={}
    for k,ids in methods.items():
        pts=t.GRID[ids]
        d=(pts-y[:,None]).norm(dim=-1).numpy()
        arr[k+'_ids']=ids.numpy()
        arr[k+'_dist']=d
        r=measure(d,z['ok'].gather(1,ids).numpy(),z['connected'].gather(1,ids).numpy())
        r.update(directional(m.angle(pts[:,0]),y))
        rows[k]=r
        scores[k]={p:float(stat(p,v)) for p,v in r.items()}
    for k,v in conf.items():arr['confidence_'+k]=v.numpy()
    def diff(a,b):
        return {p:compare(v,rows[b][p],ix,p) for p,v in rows[a].items()}
    a,b='T21_full','T19_full'
    for k in ('any3','clear_hit','valid','connected'):
        assert np.array_equal(rows[a][k],rows[b][k])
    delta=diff(a,b)
    controls={name:{k:diff(name+'_full',name+'_'+k) for k in conf if k!='full'} for name in ('T19','T21')}
    old=methods[b];new=methods[a]
    changed=(old[:,0]!=new[:,0]).numpy()
    switch=dict(count=int(changed.sum()))
    for k in ('first','within1','over6'):
        switch[k]=dict(added=int((~rows[b][k]&rows[a][k]).sum()),removed=int((rows[b][k]&~rows[a][k]).sum()))
    idx=(old==new[:,:1]).long().argmax(1)
    p=conf['full'][torch.arange(len(idx)),idx].numpy()
    risk=calibration(p[:,3],rows[a]['over6'])
    hit=calibration(p[:,1],rows[a]['first'])
    before=calibration(conf['full'][:,0,3].numpy(),rows[b]['over6'])
    passed=(delta['p90'][0]<=-.30 and delta['p90'][2]<0 and delta['over6'][2]<0 and
            delta['first'][0]>=0 and delta['within1'][0]>=0 and delta['median'][0]<=0)
    report=dict(buildings=n,walks=len(y),scores=scores,delta=delta,controls=controls,changes=switch,
                risk=risk,hit=hit,original_risk=before,passed=bool(passed))
    np.savez_compressed(OUT/(part+'_predictions.npz'),**arr)
    save(part+'_report.json',report)
    print(part,switch,delta['p90'],risk,passed)

if __name__=='__main__':
    torch.set_num_threads(3)
    if sys.argv[1]=='check':check()
    else:run(sys.argv[1])

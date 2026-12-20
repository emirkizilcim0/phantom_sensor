"""Locked final-scan experiment, using building-paired confidence intervals."""
import sys
import numpy as np
import torch
import t22_fit as c
from t22_fit import OUT,t,m,s,load,save
from t17_eval import compare,stat

def control(z,mode):
    out=dict(z)
    for key in ('radio','feat'):
        v=z[key].clone()
        if mode=='early':v[:,:2]=z[key][torch.arange(len(v))^1,:2]
        if mode=='final_only':v[:,:2]=0
        out[key]=v
    if mode=='final_only':
        out['tx']=z['tx'][:,-1:].expand_as(z['tx'])
    return out

@torch.no_grad()
def predict(z):
    x=s.inputs(z)[0]
    weights=load(m.OUT/'weights.pt')
    heads=m.predict(load(OUT/'weights.pt'),'unmatched',x)
    ref=m.predict(weights,'unmatched',x)
    raw=m.predict(weights,'joint',m.enhance(weights,x))
    picks,_=m.rank(raw,t.ts.load_decoder(),t.w.read(m.OUT/'choice.json')['params'])
    return dict(bearing=heads[1].argmax(1)*torch.pi/8,logits=heads[0],
                frozen=ref[1].argmax(1)*torch.pi/8,picks=picks)

def measures(pred,y):
    theta=m.angle(y)
    gap=m.gap(pred['bearing'],theta)
    ids=pred['picks']
    dist=(t.GRID[ids]-y[:,None]).norm(dim=-1)
    i=torch.arange(0,len(y),2)
    matched=(1+m.margin(pred['logits'],y,(i,i+1)).sign())*.5
    return dict(within45=gap<=torch.pi/4,opposite=gap>torch.pi/2,angle=torch.rad2deg(gap),
        assignment=matched.repeat_interleave(2),frozen45=m.gap(pred['frozen'],theta)<=torch.pi/4,
        first=dist[:,0]<2,any3=dist.min(1).values<2,median=dist[:,0],p90=dist[:,0],over6=dist[:,0]>6)

def split(x):
    return x.unflatten(0,(-1,2,8)).transpose(0,1).flatten(1,2)

def run(part):
    if part=='test':assert c.lock()==t.w.read(OUT/'lock.json')
    else:assert part=='val' and not (OUT/'lock.json').exists()
    z,y=c.data([(22,part)])
    assert set(z)==set(t.KEYS)|{'scan'}
    rows={};arr={'target':y.numpy(),'tx':z['tx'].numpy()}
    for mode in ('real','early','final_only'):
        v=control(z,mode)
        assert all(torch.equal(v[k],z[k]) for k in ('base','valid','scan'))
        assert torch.equal(v['radio'][:,-1],z['radio'][:,-1])
        if mode=='early':assert torch.equal(control(v,mode)['radio'],z['radio'])
        pred=predict(v)
        for k,x in pred.items():
            arr[mode+'_'+k]=x.numpy()
            if mode=='final_only':assert torch.equal(*split(x)),k
        for k,x in measures(pred,y).items():
            for route,r in zip(('bend','stay'),split(x)):
                rows.setdefault(route+'_'+mode,{})[k]=r.numpy()
    n=len(y)//16
    ix=(np.random.default_rng(2202).integers(n,size=(5000,n,1))*8+np.arange(8)).reshape(5000,-1)
    scores={k:{p:float(stat(p,v)) for p,v in r.items()} for k,r in rows.items()}
    def diff(a,b):
        return {k:compare(v,rows[b][k],ix,k) for k,v in rows[a].items()}
    delta={'motion':diff('bend_real','stay_real'),'mobile_swap':diff('bend_real','bend_early'),
           'stationary_swap':diff('stay_real','stay_early'),'vs_final':diff('bend_real','bend_final_only')}
    def effect(r,k):return rows[r+'_real'][k].astype(float)-rows[r+'_early'][k]
    delta['interaction']={k:compare(effect('bend',k),effect('stay',k),ix,k)
                          for k in ('within45','assignment','frozen45','opposite','first')}
    motion=delta['motion']['within45']
    passed=motion[0]>=.05 and motion[1]>0 and delta['mobile_swap']['within45'][1]>0
    result=dict(buildings=n,walks=len(y)//2,scores=scores,delta=delta,passed=bool(passed),upper_below_target=bool(motion[2]<.05))
    save(part+'_report.json',result)
    np.savez_compressed(OUT/(part+'_predictions.npz'),**arr)
    print(part,motion,delta['mobile_swap']['within45'],passed)
    if part=='val':save('lock.json',c.lock())

if __name__=='__main__':
    torch.set_num_threads(3)
    assert not (OUT/(sys.argv[1]+'_report.json')).exists()
    run(sys.argv[1])

"""Matched route evaluation and conditional pairing diagnostic."""
import sys
import numpy as np
import torch
import t20_fit as u
from t20_fit import t,s,m,OUT,ROUTES,load
import t19_eval as old
from t17_eval import measure,stat,compare

def shuffle(z,stop):
    donor=dict(z)
    for k in ('radio','feat'):
        v=z[k].clone()
        v[:,:stop]=v.unflatten(0,(-1,8)).roll(2,1).flatten(0,1)[:,:stop]
        donor[k]=v
    return donor

@torch.no_grad()
def predict(z):
    prev=load(m.OUT/'weights.pt')
    methods,heads=old.inference(z,prev,t.w.read(m.OUT/'choice.json'))
    methods.pop('shuffled')
    weights=load(OUT/'weights.pt')
    cfg=t.w.read(OUT/'choice.json')['params']
    dec=t.ts.load_decoder()
    axes={}
    for name,v in [('T20',z),('shuffle',shuffle(z,3)),('early',shuffle(z,2))]:
        x=s.inputs(v)[0]
        axes[name]=m.predict(weights,'unmatched',x)
        pred=m.predict(weights,'joint',u.enhance(weights,x))
        ids,heat=m.rank(pred,dec,cfg)
        methods[name]=ids
        mass=heat@m.AxisNet(True).pool
        axes[name+'_heat']=mass.clamp_min(1e-12).log()[None]
    axes['T19']=heads['T19']
    axes['T14']=heads['prior'][None]
    return methods,axes

def metrics(z,methods,axes):
    y=z['target'][:,-1]
    out={};arr={'target':y.numpy(),'tx':z['tx'].numpy()}
    for key,idx in methods.items():
        assert (idx.sort(1).values.diff(dim=1)>0).all()
        pt=t.GRID[idx]
        dist=(pt-y[:,None]).norm(dim=-1).numpy()
        r=measure(dist,z['ok'].gather(1,idx).numpy(),z['connected'].gather(1,idx).numpy())
        r.update(old.directional(m.angle(pt[:,0]),y))
        r['range_mae']=(pt[:,0].norm(dim=1)-y.norm(dim=1)).abs().numpy()
        out[key]=r
        arr.update({key+'_ids':idx.numpy(),key+'_dist':dist})
    a=torch.arange(0,len(y),2)
    for name,raw in axes.items():
        margin=m.margin(raw[0],y,(a,a+1))
        out[name+'_axis']=dict(assignment=((margin.sign()+1)*.5).repeat_interleave(2).numpy())
        if len(raw)>1:out[name+'_axis'].update(old.directional(raw[1].argmax(1)*torch.pi/8,y))
        arr[name+'_margin']=margin.numpy()
    return out,arr

def run(part):
    rows={};arrays={}
    for route in ROUTES:
        z=u.data(part,route)
        blind=s.blind(z)
        assert not set(blind).intersection(('target','ok','connected'))
        if route=='bend':
            ref=blind
            y=z['target'][:,-1]
            for v in [y,y-z['tx'][:,-1]]:
                assert (v.norm(dim=1).diff()[::2].abs()<=.50001).all()
            assert ((y[::2]*y[1::2]).sum(1)<=1e-5).all()
            assert torch.equal(shuffle(blind,2)['radio'][:,-1],blind['radio'][:,-1])
            a=torch.arange(0,len(y),2)
            cue=torch.nn.functional.one_hot(m.bins(y,True),16).float()
            assert (m.margin(cue,y,(a,a+1))==2).all()
            assert (m.margin(cue*0,y,(a,a+1))==0).all()
        else:
            assert torch.equal(y,z['target'][:,-1])
            for k in blind:assert torch.allclose(blind[k][:,-1],ref[k][:,-1],atol=1e-5),k
        result,arr=metrics(z,*predict(blind))
        rows[route]=result
        arrays.update({route+'_'+k:v for k,v in arr.items()})
        print(route,part,flush=True)
    n=len(y)//8
    ix=(np.random.default_rng(2020).integers(n,size=(5000,n,1))*8+np.arange(8)).reshape(5000,-1)
    scores={};delta={}
    for route,r in rows.items():
        scores[route]={k:{p:float(stat(p,v)) for p,v in l.items()} for k,l in r.items()}
        for key,base in [('T20','T19'),('T20','T14map'),('T20','shuffle'),('T20','early'),
                         ('T20_axis','shuffle_axis'),('T20_axis','early_axis'),('T20_heat_axis','shuffle_heat_axis')]:
            delta[route+'_'+key+'-'+base]={k:compare(v,r[base][k],ix,k) for k,v in r[key].items()}
        for key in ['T20_axis','T20_heat_axis']:
            v=r[key]['assignment']
            delta[route+'_'+key+'_chance']=compare(v,np.full_like(v,.5),ix,'assignment')
    for other in ('line','stay'):
        for key in ('T20','T14map','T20_axis','T20_heat_axis'):
            delta['bend-'+other+'_'+key]={k:compare(v,rows[other][key][k],ix,k) for k,v in rows['bend'][key].items()}
    ref=delta['bend_T20-T19']
    passed=ref['p90'][0]<=-.30 and ref['p90'][2]<0 and ref['over6'][0]<0 and min(ref[k][0] for k in ('first','any3','clear_hit'))>=-.02
    u.save(part+'_report.json',dict(buildings=n,scores=scores,delta=delta,primary_pass=bool(passed)))
    np.savez_compressed(OUT/(part+'_predictions.npz'),**arrays)
    print(scores['bend']['T20'],passed)

if __name__=='__main__':
    torch.set_num_threads(3)
    part=sys.argv[1]
    if part=='test':
        assert u.lock()==t.w.read(OUT/'lock.json') and not (OUT/'test_report.json').exists()
    else:assert part=='val' and not (OUT/'lock.json').exists()
    run(part)
    if part=='val':u.save('lock.json',u.lock())

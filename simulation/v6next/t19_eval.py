"""Fresh-building directional localization evaluation. Predictions before access to labels."""
import numpy as np
import torch
import t19_fit as m
from t19_fit import t,s,h,N,OUT,angle,gap
from t17_fit import f
from t17_eval import compare,load,measure,stat,auc

@torch.no_grad()
def inference(z,weights,cfg):
    fields,w,pairs=s.inputs(z)
    methods={k:v[0] for k,v in pairs.items()}
    dec=t.ts.load_decoder()
    methods['T14map']=f.expert(z,'map')[0][0]
    raw=s.ensemble(load(s.OUT/'models.pt'),fields)
    methods['T17']=s.resolve(raw,dec,w,pairs['T14'],t.w.read(s.OUT/'choice.json'))[0]
    methods['T18']=h.apply(fields,pairs['T14'],load(h.OUT/'models.pt'),t.w.read(h.OUT/'choice.json'))
    donor=dict(z)
    for k in ('radio','feat'):
        v=z[k]
        donor[k]=v.reshape(-1,N,3,v.shape[-1]).roll(1,1).reshape_as(v)
    heads={}
    for key,x in [('T19',fields),('shuffled',s.inputs(donor)[0])]:
        heads[key]=m.predict(weights,'direction',x)
        heads[key+'_range']=m.predict(weights,'range',x)
        pred=m.predict(weights,'joint',m.enhance(weights,x))
        ids,heat=m.rank(pred,dec,cfg['params'])
        methods[key]=ids
        if key=='T19':
            heads['joint_risk']=pred[4].sigmoid().gather(1,ids[:,:1]).flatten()
            heads['joint_heat']=heat
    heads['unmatched']=m.predict(weights,'unmatched',fields)
    mass=pairs['T14'][1]@m.AxisNet(True).pool
    heads['prior']=mass.clamp_min(1e-9).log()
    return methods,heads

def directional(theta,y):
    d=gap(theta,angle(y))
    return dict(within45=(d<=torch.pi/4).numpy(),opposite=(d>torch.pi/2).numpy(),
                degrees=torch.rad2deg(d).numpy())

def matched(scores,y,draws):
    a,b=m.pairs(y)
    rooms=(a//N).numpy()
    counts=np.bincount(rooms,minlength=len(y)//N)
    denom=counts[draws].sum(1)
    assert denom.min()>0
    result=dict(n=len(a),buildings=int((counts>0).sum()))
    stats={}
    for key,logits in scores.items():
        q=m.margin(logits,y,(a,b))
        wins=(q.sign().numpy()+1)*.5
        per=np.bincount(rooms,weights=wins,minlength=len(counts))
        stats[key]=(wins.mean(),per[draws].sum(1)/denom)
    for key in ('unmatched','shuffled','prior'):
        stats['gain_vs_'+key]=tuple(a-b for a,b in zip(stats['T19'],stats[key]))
    for k,(v,r) in stats.items():
        result[k]=[float(v),*np.percentile(r,[2.5,97.5]).tolist()]
    return result

def assess(z,methods,heads):
    y=z['target'][:,-1]
    n=len(y)//N
    draws=np.random.default_rng(1919).integers(n,size=(5000,n))
    ix=(draws[:,:,None]*N+np.arange(N)).reshape(len(draws),-1)
    rows={};arrays={'target':y.numpy()}
    for key,idx in methods.items():
        assert (idx.sort(1).values.diff(dim=1)>0).all()
        pt=t.GRID[idx]
        dist=(pt-y[:,None]).norm(dim=-1).numpy()
        r=measure(dist,z['ok'].gather(1,idx).numpy(),z['connected'].gather(1,idx).numpy())
        r.update(directional(angle(pt[:,0]),y))
        r['range_mae']=(pt[:,0].norm(dim=1)-y.norm(dim=1)).abs().numpy()
        rows[key]=r
        arrays.update({key+'_ids':idx.numpy(),key+'_dist':dist})
    for key in ('T19','unmatched','shuffled'):
        out=heads[key]
        theta=out[1].argmax(1)*torch.pi/8
        rows[key+'_axis']=directional(theta,y)
        arrays[key+'_bearing']=theta.numpy()
    for key in ('T19','shuffled'):
        prob=heads[key+'_range'][0].softmax(1)
        distance=prob@((torch.arange(8)+.5)*.8)
        rows[key+'_axis']['range_mae']=(distance-y.norm(dim=1)).abs().numpy()
        arrays[key+'_distance']=distance.numpy()
    for k,v in heads.items():arrays['raw_'+k]=v.numpy()
    scores={k:{name:stat(name,v) for name,v in row.items()} for k,row in rows.items()}
    def difference(k,ref):
        return {name:compare(v,rows[ref][name],ix,name) for name,v in rows[k].items() if name in rows[ref]}
    delta={k:difference('T19',k) for k in methods if k!='T19'}
    axis={k:difference('T19_axis',k) for k in ['unmatched_axis','shuffled_axis','T14','T19']}
    pair=matched(dict(T19=heads['T19'][0],unmatched=heads['unmatched'][0],
                      shuffled=heads['shuffled'][0],prior=heads['prior']),y,draws)
    risk=heads['joint_risk'].numpy()
    opp=rows['T19']['opposite']
    cut=risk.argsort().reshape(2,-1)
    ref=delta['T14']
    report=dict(n=len(y),buildings=n,scores=scores,delta=delta,axis_delta=axis,pairs=pair,
        risk_auc=auc(risk,opp),opposite_by_risk=opp[cut].mean(1).tolist(),
        direction_pass=bool(axis['shuffled_axis']['within45'][1]>0 and pair['T19'][1]>.5),
        promotion=bool(ref['p90'][0]<=-.30 and ref['p90'][2]<0 and ref['over6'][0]<0
                       and min(ref[k][0] for k in ('first','any3','clear_hit'))>=-.02))
    return report,arrays

if __name__=='__main__':
    torch.set_num_threads(3)
    m.verify()
    assert m.hashes()==t.w.read(OUT/'lock.json')
    assert not (OUT/'test_report.json').exists()
    z=m.data('test')
    report,arrays=assess(z,*inference(s.blind(z),load(OUT/'weights.pt'),t.w.read(OUT/'choice.json')))
    np.savez_compressed(OUT/'test_predictions.npz',**arrays)
    m.save('test_report.json',report)
    print(report['scores']['T19'],report['direction_pass'],report['promotion'])

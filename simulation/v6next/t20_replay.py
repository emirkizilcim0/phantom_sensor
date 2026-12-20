"""Exploratory controls after the locked comparison, no tuning."""
import torch
import numpy as np
import t20_fit as u
from t20_fit import s,t,m,OUT,load
from t20_eval import shuffle,metrics,compare,stat

@torch.no_grad()
def replay():
    assert u.lock()==t.w.read(OUT/'lock.json')
    z=u.data('test','bend')
    blind=s.blind(z)
    partner=dict(blind)
    for k in ('radio','feat'):
        partner[k]=blind[k][torch.arange(len(blind[k]))^1]
    out={}
    saved=np.load(OUT/'test_predictions.npz')
    arrays={}
    for model,folder in [('T19',m.OUT),('T20',OUT)]:
        weights=load(folder/'weights.pt')
        enhance=m.enhance if model=='T19' else u.enhance
        ids={}
        for key,a in [('full',blind),('other',shuffle(blind,3)),('early',shuffle(blind,2)),('partner',partner)]:
            x=enhance(weights,s.inputs(a)[0])
            pred=m.predict(weights,'joint',x)
            ids[key]=m.rank(pred,t.ts.load_decoder(),t.w.read(folder/'choice.json')['params'])[0]
        assert np.array_equal(ids['full'].numpy(),saved['bend_'+model+'_ids'])
        rows,arr=metrics(z,ids,{})
        arrays.update({model+'_'+k:v for k,v in arr.items()})
        n=len(x)//8
        ix=(np.random.default_rng(2020).integers(n,size=(5000,n,1))*8+np.arange(8)).reshape(5000,-1)
        out[model]={k:{p:compare(rows['full'][p],v,ix,p) for p,v in r.items()} for k,r in rows.items() if k!='full'}
        radius=t.GRID[ids['full'][:,0]].norm(dim=1)
        out[model]['median_radius']=float(radius.median())
        out[model]['median_truth_radius']=float(z['target'][:,-1].norm(dim=1).median())
    u.save('exploratory.json',out)
    np.savez_compressed(OUT/'exploratory.npz',**arrays)
if __name__=='__main__':
    torch.set_num_threads(3)
    replay()

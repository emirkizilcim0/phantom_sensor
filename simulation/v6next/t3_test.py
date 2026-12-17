"""Fixed fresh-building evaluation. Predictions saved once. No use of test data in fitting."""
import numpy as np
import torch
from t3_data import TL,data
from t3_radio import features,meta,load_radio,correction,pairs
from t3_search import load_maps,sequence,logit,OUT,read,budget

@torch.no_grad()
def locked(kind,b,ri,x):
    net=TL.MH(use_csi=kind=='csi')
    ck=TL.T2.CACHE/'ckpt'/f'DIV5_{kind}'/'best.pt'
    net.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['state'])
    net=net.eval().cuda()
    pred=[]
    for i in range(0,len(ri),64):
        j=ri[i:i+64]
        out=net(x[i:i+64].float(),TL.geo_of(b,j),b.maps[j].float(),b.mask[j])
        ix=out['hyp_logit'].argsort(1,descending=True)
        pred.append(out['hyp_xy'].gather(1,ix[:,:,None].expand(-1,-1,2)))
    return torch.cat(pred)

@torch.no_grad()
def evaluate(c):
    dst=OUT/'predictions.npz'
    assert not dst.exists()
    val=read(OUT/'validation.json')
    maps=load_maps()
    radio=load_radio()
    raw=[]
    b,rows,v=data('new',8,124057,features,True,raw)
    c.check(30)
    st,tx,y,donor,i=meta(b,rows)
    shift=b.center[i]
    preds={}
    x=torch.cat(raw)
    raw.clear()
    for kind in ('csi','nocsi'):
        preds['old_'+kind]=locked(kind,b,i,x)
    del x
    prior=logit(maps,b.view)[i]
    preds['map']=sequence(maps,prior)+shift[:,None]
    k,l=pairs(rows).T
    assert torch.equal(i[k],i[l])
    assert torch.equal(k.sort().values,torch.arange(len(k),device='cuda'))
    a=val['experimental']
    for key,inputs in v.items():
        score=correction(radio,inputs,st,tx)
        preds[key]=sequence(maps,prior+a*score)+shift[:,None]
        if key=='x':
            perm=torch.empty_like(score)
            perm[k]=score[l]
            preds['shuffled']=sequence(maps,prior+a*perm)+shift[:,None]
            rf=score
    for p in preds.values():assert p.shape==(len(rows),3,2) and torch.isfinite(p).all()
    with dst.open('xb') as f:
        np.savez_compressed(f,**{k:v.cpu().numpy() for k,v in preds.items()},rows=rows,
            names=np.array(b.rooms),target=(y+shift).cpu().numpy(),donor=(donor+shift).cpu().numpy(),
            maps=b.view.cpu().numpy(),shift=b.center.cpu().numpy(),stops=b.stops.cpu().numpy(),
            tx=b.tx.cpu().numpy(),prior=prior.cpu().numpy(),rf=rf.cpu().numpy())
    print('Saved',len(rows),'trials',len(b.rooms),'rooms')

if __name__=='__main__':
    with budget().Budget('T3 locked evaluation',240) as c:
        c.watchdog()
        evaluate(c)

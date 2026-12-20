"""Post-test exploratory warning analysis. Freeze the median validation risk, never optimize on test."""
import numpy as np
import torch
import t14_fit as t

@torch.no_grad()
def main():
    assert t.hashes()==t.w.read(t.OUT/'lock.json')
    val=t.extract('val')
    states=torch.load(t.OUT/'focus.pt',weights_only=True,map_location='cpu')['full']
    pred=t.forward(t.load(states,True),val)
    idx,_=t.decode(pred,val,t.w.read(t.OUT/'choice.json')['full'])
    threshold=float(np.median(pred[3].sigmoid().gather(1,idx[:,:1]).numpy()))
    a=np.load(t.OUT/'test_predictions.npz')
    risk=a['full_risk']
    out=dict(threshold=threshold,source='validation median, exploratory after aggregate test')
    for name,mask in [('recommend',risk<threshold),('warn',risk>=threshold)]:
        row=dict(walks=int(mask.sum()),buildings=int(mask.reshape(-1,t.N).any(1).sum()))
        for model in ('full','T12','map'):
            d=a[model+'_dist'][mask]
            row[model]=dict(median=np.median(d[:,0]),p90=np.percentile(d[:,0],90),
                first=(d[:,0]<2).mean(),over6=int((d[:,0]>6).sum()),any3=(d.min(1)<2).mean())
        out[name]=row
    t.save('warnings.json',out)
    print(out)
if __name__=='__main__':
    torch.set_num_threads(3)
    main()

"""CPU-only diagnostic. Same parameterization and optimization, one stream at a time."""
import sys,time
import numpy as np
import torch
import t4_rank as rank
from t4_rooms import OUT,read,save
from t3_audit import sidew
from t4_evaluate import bootstrap,ci

class CPU:
    def __init__(self):self.start=time.monotonic()
    def check(self,_):
        if time.monotonic()-self.start>450:raise RuntimeError('CPU timeout')

def mask(d,k):
    u=d['natural'].copy()
    u[:,:,(slice(34,None) if k=='complex' else slice(0,34))]=0
    d['natural']=u

def run(test=False):
    torch.set_num_threads(2)
    cpu=CPU()
    for k in ('complex','magnitude'):
        rank.OUT=OUT/k
        rank.OUT.mkdir(exist_ok=True)
        if not test:
            train=dict(np.load(OUT/'train.npz'))
            val=dict(np.load(OUT/'val.npz'))
            for d in (train,val):mask(d,k)
            for seed in rank.SEEDS:
                rank.fit(train,val,'natural',seed,cpu,'cpu')
            res=rank.calibrate(val,'natural','cpu')
            save(rank.OUT/'validation.json',res)
            print(k,res['assignment'],res['experimental'],flush=True)
        else:
            d=dict(np.load(OUT/'new.npz'))
            mask(d,k)
            r=d['rows']
            rid=r[:,0].astype(int)
            c=read(rank.OUT/'validation.json')
            s=rank.score(d,'natural','cpu')
            i=(d['prior'][rid]+c['experimental']*s).argmax(1)
            hit=np.linalg.norm(d['proposals'][rid]-d['y'][:,None],axis=2)<2
            sh=np.zeros(len(i))
            for g in rank.groups(r):sh[g]=hit[g][:,i[g]].mean(1)
            pair=rank.paired_indices(d)
            delta=rank.differences(s,pair)
            rooms=rid[pair[0]]
            rate=np.array([np.mean((delta[rooms==j]>0)+.5*(delta[rooms==j]==0)) for j in np.unique(rooms)])
            w=sidew(d['y'])
            res=dict(assignment=float(rate.mean()),interval=ci(bootstrap(len(rate))@rate/len(rate)),
                     hit=float(np.average(hit[np.arange(len(r)),i],weights=w)),shuffled=float(np.average(sh,weights=w)))
            print(k,res)
            save(rank.OUT/'scores.json',res)
if __name__=='__main__':run(len(sys.argv)>1 and sys.argv[1]=='evaluate')

"""Development-only causality, registration, feature and optimizer tests."""
import torch
import t12_train as t
import numpy as np
def verify():
    torch.set_num_threads(2)
    torch.manual_seed(193)
    net=t.MobileSearch()
    eye=torch.zeros(2,1,24,24);eye[:,0,10,8]=1
    out=net.align(eye,torch.tensor([[.6,0.],[0.,-.6]]))
    assert out[0,0,10,7]>.9999 and out[1,0,11,8]>.9999
    d={k:v.clone() for k,v in t.features('train',smoke=True).items()}
    def run(z):return net(*(z[k] for k in t.KEYS))[0]
    assert torch.allclose(run(d)[:,:2],run({k:v[:,:2] for k,v in d.items()}))
    z={k:v.clone() for k,v in d.items()}
    z['radio'][:,2]=torch.randn_like(z['radio'][:,2])
    assert torch.equal(run(z)[:,:2],run(d)[:,:2])
    assert not torch.allclose(run(z)[:,2],run(d)[:,2])
    z['radio'][:]=0
    assert not torch.allclose(run(z)[:,-1],run(d)[:,-1])
    for seed in range(10):
        z={k:v.clone() for k,v in d.items()}
        t.augment(z,np.random.default_rng(seed))
        a,b=[(v['target']-v['tx']).norm(dim=-1) for v in (z,d)]
        assert torch.allclose(a,b)
    loss,_=t.objective(net,z)
    loss.backward()
    assert net.motion[0].weight.grad.abs().sum()>0
    print('PASS causality, pose registration, common final input, augmentation, motion gradient')
if __name__=='__main__':verify()

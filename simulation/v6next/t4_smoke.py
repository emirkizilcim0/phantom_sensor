"""CPU synthetic smoke test of candidate permutations, paired controls and bootstrap."""
import torch,numpy as np
from t4_rank import RegionNet, votes, groups
from t4_evaluate import ranking
from t4_signal import rooms,placement,TL
def smoke():
    torch.set_num_threads(2)
    torch.manual_seed(731)
    n=RegionNet().eval()
    x,s,t,p=[torch.randn(*q) for q in [(16,5,68),(16,5,2),(16,2),(16,3,2)]]
    z=votes([n],x,s,t,p)
    torch.testing.assert_close(z[:,[1,2,0]],votes([n],x,s,t,p[:,[1,2,0]]))
    torch.testing.assert_close(z,votes([n],x[:,[2,1,0,4,3]],s[:,[2,1,0,4,3]],t,p))
    torch.testing.assert_close(z,votes([n],x,-s,-t,-p))
    # Balanced artificial population. Signal exactly identifies its assigned region.
    rid=np.repeat(np.arange(28),48)
    y=np.tile(np.arange(3),len(rid)//3)
    rows=np.zeros((len(y),6))
    rows[:,0]=rid
    rows[:,3]=np.arange(len(y))%4
    g=np.tile(np.array([[0.,-3.],[1.,2.],[4.,-1.]]),(28,1,1))
    target=g[rid,y]
    d=dict(names=np.arange(28),rows=rows,proposals=g,old=g,donor=target,y=target)
    choice={k:y if k in ['natural','plant'] else np.zeros(len(y),int) for k in ['natural','plant','map','swap','pure','off','hi','b3']}
    rf={'natural':np.eye(3)[y],'off':np.zeros((len(y),3))}
    m=ranking(d,rf,choice)
    assert abs(m['first']['shuffled']-1/3)<1e-8
    np.testing.assert_allclose([m['first']['natural'],m['first']['map']],[1,.25],atol=1e-10)
    assert m['assignment']['off']['all']['rate']==.5 and m['assignment']['natural']['all']['rate']==1
    print('permutation, sign, true, null and bootstrap checks passed')
    # Validate the simulator positions and feature transform using CPU receiver data.
    r=rooms('val')
    a=placement(r)
    print('val proposals',a['proposals'].shape)
    from t4_rank import paired_indices
    a['rows']=TL.schedule(None,r,12,435190)
    a['y']=np.array([r[int(i)]['positions'][int(j)] for i,j in a['rows'][:,:2]])
    print('val eligible pairs',paired_indices(a).shape)
if __name__=='__main__':smoke()

"""Train a zero-floor-plan single-scan search prior on the training buildings only."""
from t6_walk import *
import torch
from models.walk_search import SearchHeatmap,scan_map,XY
from torch.nn import functional as F

def examples():
    sim.AREA_DIR=AREAS
    rng=np.random.default_rng(664)
    for meta in read(OUT/'rooms.json'):
        if meta['part']!='train':continue
        w=sim.load_window(meta['name'],meta['window'])
        clear=distance_transform_edt(np.pad(w.floor&~w.occ,1))[1:-1,1:-1]*w.res
        pos=w.origin+(np.argwhere(clear>.425)[:,::-1]+.5)*w.res
        for r in pos[rng.integers(len(pos),size=48)]:
            ranges=lc.raycast(w,np.r_[r,0.])[0]
            delta=pos-r
            length=np.linalg.norm(delta,axis=1)
            phi=np.rint(-np.degrees(np.arctan2(delta[:,1],delta[:,0]))).astype(int)
            # Simulated target centres, hidden even allowing space for the body.
            ok=(length>=1.2)&(length<6.3)&(length>ranges[phi%360]+.42)
            candidates=delta[ok]
            if len(candidates)<100:continue
            points=candidates[rng.integers(len(candidates),size=128)]
            idx=np.floor(points/.6+12).astype(int)
            dens=np.bincount(idx[:,1]*24+idx[:,0],minlength=576)/128
            near=(((XY[:,None]-points)**2).sum(-1)<4).mean(1)
            i,j=w.to_cell(r+XY)
            valid=(i>=0)&(j>=0)&(i<clear.shape[0])&(j<clear.shape[1])
            space=np.zeros(len(XY))
            space[valid]=clear[i[valid],j[valid]]>.30
            d=lc.to_rplidar(np.where(ranges<lc.MAX_RANGE,ranges+rng.normal(0,.01,360),ranges))[1]
            d[rng.random(360)<rng.uniform(0,.06)]=0
            yield scan_map(d,0),np.stack([dens,near,near*space])
def fit():
    torch.set_num_threads(2)
    torch.manual_seed(669)
    x,y=(torch.tensor(np.stack(a),dtype=torch.float32) for a in zip(*examples()))
    print(len(x),'training maps',flush=True)
    net=SearchHeatmap()
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    for step in range(801):
        i=torch.randint(len(x),(20,))
        a,b=x[i],y[i].view(-1,3,24,24)
        for dim in (-1,-2):
            if torch.rand(())<.5:a,b=a.flip(dim),b.flip(dim)
        if torch.rand(())<.5:a,b=a.transpose(2,3),b.transpose(2,3)
        b=b.flatten(2)
        p=net(a)
        loss=-(p[:,0].log_softmax(1)*b[:,0]).sum(1).mean()+6*F.binary_cross_entropy_with_logits(p[:,1:],b[:,1:])
        opt.zero_grad();loss.backward();opt.step()
        if step==600:opt.param_groups[0]['lr']=.0006
        if step%200==0:print(step,round(loss.item(),4),flush=True)
    with (OUT/'search.pt').open('xb') as f:torch.save(net.state_dict(),f)
if __name__=='__main__':fit()

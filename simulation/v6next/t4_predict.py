"""Standalone simulation predictor. No simulator layouts, subject positions or empty templates as inputs."""
import torch
import numpy as np
from t4_signal import feature
from t4_floor import Screen,S
from t4_rank import votes,load,OUT,read

class RegionPicker:
    """Coordinates in metres from stop 1, forward and left. The caller decides presence separately."""
    def __init__(self):
        self.screen=Screen()
        self.floor_weight=read(OUT/'floor_selection.json')['weight']
        self.networks=load('natural')
        self.gains=read(OUT/'rank_selection.json')['natural']

    @torch.inference_mode()
    def proposals(self,online,stops):
        grid=np.asarray(online)
        if grid.shape!=(2,96,96) or not np.isin(grid,[0,1]).all() or (grid[0]*grid[1]).any():
            raise ValueError('Expected a binary occupied/free pair without overlapping labels')
        route=np.asarray(stops)
        if route.shape!=(5,2) or not np.isfinite(route).all() or np.linalg.norm(route[0])>.01:
            raise ValueError('Expected five route-frame (forward,left) positions from stop one')
        if not 0<route[2,0]<=4 or abs(route[2,1])>.01:
            raise ValueError('Invalid middle stop for DIV5')
        m,d=S.center(grid,route[2,0]-2.)
        a,g=self.screen.encode(torch.as_tensor(m,dtype=torch.float32)[None])
        xy,prior=self.screen.candidates(a,g,self.floor_weight)
        return xy[0].numpy()+d+[2.,0.],prior[0].numpy()

    @torch.inference_mode()
    def rank_features(self,xy,prior,stops,tx,features,mode='validation'):
        if mode not in ('validation','map','experimental'):
            raise ValueError('Unknown scoring mode')
        cast=lambda a:torch.as_tensor(a,dtype=torch.float32)
        rf=cast(features)
        if rf.shape!=(5,68) or not torch.isfinite(rf).all():
            raise ValueError('Expected finite features for five stops')
        if np.shape(tx)!=(2,) or not np.isfinite(tx).all():raise ValueError('Invalid transmitter pose')
        z=votes(self.networks,rf[None],cast(stops)[None],cast(tx)[None],cast(xy)[None])[0].numpy()
        gain={'validation':self.gains['accepted'],'experimental':self.gains['experimental'],'map':0.}[mode]
        combined=prior+gain*z
        order=np.argsort(-combined,kind='stable')
        return dict(centres_m=xy,order=order,first_m=xy[order[0]],map_logits=prior,radio_logits=z,gain=gain)

    @torch.inference_mode()
    def __call__(self,online,stops,tx,iq,mode='validation'):
        h=torch.as_tensor(iq)
        if not torch.is_complex(h) or h.shape!=(5,1000,52) or not torch.isfinite(h).all():
            raise ValueError('Expected five 100 Hz complex CSI windows, 1000 packets and 52 carriers each')
        if (h.abs().sum(-1)==0).any():raise ValueError('Missing packet')
        xy,prior=self.proposals(online,stops)
        return self.rank_features(xy,prior,stops,tx,feature(h)[0],mode)

def verify():
    torch.set_num_threads(2)
    model=RegionPicker()
    d=dict(np.load(OUT/'new.npz'))
    z=dict(np.load(OUT/'decisions.npz'))
    trial=d['rows'][:,0].astype(int)
    matched=0
    for i,n in enumerate(d['names']):
        online=np.load(OUT/'buildings'/f'maps_{n}.npz')['DIV5'][-1,:2]
        st=d['st'][i]+[2,0]
        tx=d['tx'][i]+[2,0]
        points,pr=model.proposals(online,st)
        np.testing.assert_allclose(points,d['proposals'][i]+[2,0],atol=2.e-6)
        np.testing.assert_allclose(pr,d['prior'][i],atol=2.e-5)
        for j in np.flatnonzero(trial==i)[:5]:
            guess=model.rank_features(points,pr,st,tx,d['natural'][j],'experimental')
            np.testing.assert_allclose(guess['radio_logits'],z['rf_natural'][j],atol=1.e-5)
            assert guess['order'][0]==z['natural'][j]
            matched+=1
    h=torch.randn(5,1000,52,dtype=torch.complex64)
    assert model(online,st,tx,h)['centres_m'].shape==(3,2)
    try:model(online,st,tx,h.real)
    except ValueError:pass
    else:raise AssertionError('Missing phase silently accepted')
    print('CPU replays matched',matched)

if __name__=='__main__':verify()

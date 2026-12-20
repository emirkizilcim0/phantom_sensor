"""Additional LiDAR-only supervision inside the 64 prior training buildings."""
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import t23_data as g
from t23_data import w,m
BASE=g.BASE.parent/'transfer_24'
OUT=g.OUT.parent/'transfer_24'
AX=(np.arange(24,dtype=np.float32)-11.5)*.6
XY=np.stack(np.meshgrid(AX,AX),-1).reshape(-1,2)

def truth(origin,res,clear,end):
    x,y=np.floor((XY+end-origin)/res).astype(int).T
    h,l=clear.shape
    inside=(x>=0)&(y>=0)&(x<l)&(y<h)
    ok=inside.copy()
    ok[inside]=clear[y[inside],x[inside]]>.30
    return np.stack([inside,ok])

def views(row):
    name=row['name']
    rng=np.random.default_rng(row['seed']+24000)
    z=np.load(g.BASE/'areas'/(name+'.npz'))
    w.sim.AREA_DIR=g.BASE/'areas'
    lo=z['origin']
    extent=z['res']*np.array(z['floor'].shape[::-1])
    out=[]
    for trial in range(55):
        size=min(rng.uniform(8.,12.),extent.min()-.1)
        xy=lo+rng.random(2)*(extent-size)
        win=w.sim.load_window(name,[*xy,*(xy+size)])
        clear=m.clear_of(win)
        loc=np.argwhere(clear>.43)
        if len(loc)<400:continue
        for i in rng.choice(len(loc),size=16):
            end=win.origin+(loc[i,::-1]+.5)*win.res
            a=rng.integers(8)*np.pi/4
            u=np.array([np.cos(a),np.sin(a)])
            v=np.array([-u[1],u[0]])*rng.choice([-1,1])
            p=np.stack([end-u-v,end-v,end])
            if not m.ok_pts(win,clear,np.vstack([np.linspace(x,y,51) for x,y in zip(p,p[1:])]),.34).all():continue
            ranges=np.stack([w.lc.raycast(win,np.r_[pt,0.])[0] for pt in p])
            out.append((ranges,p-end,truth(win.origin,win.res,clear,end)))
            break
        if len(out)==20:break
    return out

if __name__=='__main__':
    BASE.mkdir(exist_ok=True)
    rows=w.read(g.OUT/'train.json')
    with Pool(5) as pool:data=pool.map(views,rows)
    print('View counts',sum(map(len,data)),min(map(len,data)))
    assert all(data)
    a,b,c=map(np.stack,zip(*(item for group in data for item in group)))
    g.d.d.save(BASE/'views.npz',ranges=a,pose=b,truth=c,counts=list(map(len,data)),names=[r['name'] for r in rows])

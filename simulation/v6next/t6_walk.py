"""Continuous walking during each actual Pygame listen, paired occupied/empty stops."""
import sys,json,time
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from scipy.ndimage import distance_transform_edt
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'slam')]
from simulation import procedural_building as pb, lidar_conditions as lc, s3dis_robot_mission as sim
OUT=ROOT/'slam_out/v6_next/transfer_06'
AREAS=OUT/'buildings'
N=800
def read(path):return json.loads(path.read_text())
def save(path,d):
    with path.open('x') as f:json.dump(d,f,indent=2)

def walk(mask,win,rng,starts):
    for _ in range(45):
        if not len(starts):break
        p=starts[rng.integers(len(starts))]
        direction=rng.uniform(-np.pi,np.pi)
        path=[]
        for j in range(9):
            for k in range(24):
                th=direction+rng.normal(0,.52) if k<5 else rng.uniform(-np.pi,np.pi)
                u=np.array([np.cos(th),np.sin(th)])
                xy=p+np.arange(101)[:,None]*u*rng.uniform(.0055,.009)
                i,l=win.to_cell(xy)
                if i.min()>=0 and l.min()>=0 and i.max()<len(mask) and l.max()<mask.shape[1] and mask[i,l].all():
                    path.append(xy[:-1]);p=xy[-1];direction=th;break
            else:break
        if len(path)==9:
            q=np.concatenate(path)
            if np.linalg.norm(q[400]-q[799])>=1.:return q

def plan(i):
    seed=619400+i
    maps,_=pb.build(seed,v2=(i%4==0))
    sim.AREA_DIR=AREAS
    area=f'Walk6_{i:03}'
    np.savez_compressed(AREAS/(area+'.npz'),**maps)
    rng=np.random.default_rng(seed+140)
    low=maps['origin']
    high=low+maps['res']*np.array(maps['floor'].shape[::-1])
    size=min(10.,(high-low).min()-.2)
    for _ in range(16):
        xy=rng.uniform(low,high-size)
        box=[*xy,*(xy+size)]
        w=sim.load_window(area,box)
        pad=np.pad(w.floor&~w.occ,1)
        safe=distance_transform_edt(pad)[1:-1,1:-1]*w.res>.425
        loc=np.argwhere(safe)
        if len(loc)<500:continue
        pos=w.origin+(loc[:,::-1]+.5)*w.res
        robot=pos[rng.integers(len(pos))]
        pose=np.r_[robot,0.]
        ranges=lc.raycast(w,pose)[0]
        if (ranges>2).mean()<.2:continue
        delta=pos-robot
        dist=np.linalg.norm(delta,axis=1)
        dirs=lc.beam_dirs(0.)
        phi=np.arctan2(dirs[:,1],dirs[:,0])
        lookup=np.argsort(phi)
        mid=np.searchsorted(phi[lookup],np.arctan2(delta[:,1],delta[:,0]))
        jj=lookup[(mid[:,None]+np.arange(-26,26))%360]
        proj=(delta[:,None]*dirs[jj]).sum(2)
        disc=.42**2-dist[:,None]**2+proj**2
        hidden=~((disc>0)&(proj-np.sqrt(disc.clip(0))<ranges[jj])).any(1)
        hidden&=(dist>1.2)&(dist<6.3)
        if hidden.sum()<560:continue
        h=np.zeros_like(safe);h[tuple(loc[hidden].T)]=True
        starts=pos[hidden]
        paths=[]
        for j in range(6):
            q=walk(h,w,rng,starts)
            if q is None:break
            paths.append(q)
        if len(paths)<6:continue
        visible=pos[(~hidden)&(dist>1.3)&(dist<4.0)]
        if not len(visible):continue
        # Known Tx on the robot's side. No target conditioning.
        cand=pos[(dist>1)&(dist<4)]
        if not len(cand):continue
        tx=cand[rng.integers(len(cand))]
        # Full 360-ray checks at every scheduled scan for a conservative leg envelope.
        for q in paths:
            for c in q[np.arange(0,N,100/5.5).astype(int)]:
                f=robot-c;b=dirs@f
                disc=b*b-f@f+.36**2
                t=-b-np.sqrt(disc.clip(0))
                if ((disc>0)&(t>.12)&(t<ranges)).any():raise AssertionError('visible')
        # One actually visible moving example, with contrastive empty stops.
        good=safe.copy()
        front=(dist>1)&(dist<5)&(dist+.11<ranges[lookup[mid%360]])
        good[:]=False;good[tuple(loc[front].T)]=True
        v=walk(good,w,rng,pos[front])
        if v is None:continue
        if not all((lc.raycast(w,pose,[(c,.11,0)])[1]==0).any() for c in v[::18]):continue
        paths.extend([v,paths[0],paths[1],paths[2]])
        labels=np.array([1]*6+[2,0,0,0])
        np.savez_compressed(OUT/f'{area}.npz',walk=np.stack(paths),labels=labels,robot=robot,tx=tx,ranges=ranges)
        from t3_rooms import digest
        return dict(name=area,window=box,seed=seed,digest=digest(maps['occ']))

class Feed:
    """Run the actual simulation worker without a GUI. Discard its empty calibration message."""
    def __init__(self,labels,seed):
        self.order=list(np.random.default_rng(seed).permutation(len(labels)))
        self.labels=labels
        self.entry=-1;self.segs=[];self.data=np.empty((len(labels),N,52),np.float32)
    def poll(self):return len(self.segs)*50>=N
    def send(self,msg):
        if msg[0]=='error':raise RuntimeError(msg[1])
        if msg[0]=='seg':self.segs.append(msg[2])
    def recv(self):
        if self.entry>=0:
            self.data[self.entry]=np.concatenate(self.segs)
        if not self.order:return None
        self.entry=int(self.order.pop());self.segs=[]
        return ('start',self.robot,self.entry*900,[bool(self.labels[self.entry]),False,False,False],self.entry)

def render(meta):
    import robot_rx_interactive as live
    sim.AREA_DIR=AREAS
    name=meta['name'];dst=OUT/'radio'/(name+'.npy')
    if dst.exists():
        assert np.load(dst).shape==(10,N,52)
        return
    z=np.load(OUT/(name+'.npz'))
    feed=Feed(z['labels'],meta['seed'])
    feed.robot=z['robot']
    people=[z['walk'].reshape(-1,2)]*4
    live.csi_worker(feed,name,meta['window'],[*z['tx'],sim.TX_HEIGHT],200000,5,people)
    assert np.isfinite(feed.data).all() and feed.data.max()>0
    with dst.open('xb') as f:np.save(f,feed.data)

def main():
    AREAS.mkdir(exist_ok=True,parents=True)
    (OUT/'radio').mkdir(exist_ok=True)
    if not (OUT/'rooms.json').exists():
        found=[]
        with Pool(4) as workers:
            for r in workers.imap(plan,range(1,121)):
                if r is None:continue
                r['part']='train' if len(found)<24 else 'val' if len(found)<32 else 'test'
                found.append(r)
                if len(found)==44:break
        assert len(found)==44 and len(set(r['digest'] for r in found))==44
        save(OUT/'rooms.json',found)
    manifest=OUT/'rooms.json'
    if '--device-check' in sys.argv:
        manifest=OUT/'device_rooms.json'
        if not manifest.exists():
            found=[]
            for i in range(201,231):
                r=plan(i)
                if r is not None:
                    r['part']='device'
                    found.append(r)
                if len(found)==6:break
            assert len(found)==6 and len(set(r['digest'] for r in found+read(OUT/'rooms.json')))==50
            save(manifest,found)
    import gpu_budget as g
    g.CAP_S=1700.;g.PHASE_CAP_S=None;g.LEDGER=OUT/'gpu.jsonl';g.HEART=OUT/'.heartbeat.json'
    with g.Budget('T6 walking',30) as budget:
        budget.watchdog()
        for r in read(manifest):
            budget.check(32)
            t=time.time()
            render(r)
            print(r['name'],round(time.time()-t,1),round(budget.left()),flush=True)

if __name__=='__main__':main()

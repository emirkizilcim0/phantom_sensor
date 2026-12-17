"""Stationary CPU replay of Pygame scans & CSI. Fixed robot pose to isolate sensing from SLAM drift."""
from t6_walk import *
import torch
from person_fusion_mp import MultiPersonFusion
from models.funnel import contains
from person_fusion import HISTORY,HOP
torch.set_num_threads(1)
CACHE=OUT/'replay'

def trial(z,w,j,amp,seed):
    robot=z['robot']
    f=MultiPersonFusion(ROOT/'slam_out',robot,z['tx'])
    f.csi_start(robot)
    rng=np.random.default_rng(seed)
    xyz=z['walk'][j]
    step=np.diff(xyz,axis=0,append=xyz[-1:])
    hd=np.arctan2(step[:,1],step[:,0])
    ph=np.cumsum(np.linalg.norm(step,axis=1))*2*np.pi/1.2
    rec=[]; snaps=[];end=HISTORY
    for k in np.r_[np.arange(0,N,100/5.5).astype(int),N]:
        if z['labels'][j]==2:
            bodies=[(c,r,0) for c,r in sim.leg_circles(xyz[k],hd[k],ph[k])]
            r=lc.raycast(w,np.r_[robot,0.],bodies)[0]
        else:r=z['ranges']
        r=np.where(r<lc.MAX_RANGE,np.clip(r+rng.normal(0,.01,360),.12,lc.MAX_RANGE-.01),r)
        a,d=f.clean(*lc.to_rplidar(r),0.)
        while end<=k:
            f.csi_window(end/100,amp[end-HISTORY:end]);end+=HOP
        f.scan(k/100,1/5.5,a,d,robot,0.,False)
        if k<400+len(rec)*50:continue
        rep=f.report(k/100,robot)
        pk=f.localization_peak
        fu=rep['funnel']
        rec.append([k,f.csi['score'],rep['p_presence_net'],rep['p_person'],rep['p_localization_net'],
                    rep['count'],rep['count_visible'],rep['count_hidden'],
                    *(pk[:2]-robot if pk is not None else [np.nan]*2),
                    pk[3] if pk is not None else 0,
                    bool(fu),bool(fu and contains(fu,robot,xyz[k])),
                    f.detection_score or 0.])
        snaps.append(d)
    assert len(rec)==9
    return np.array(rec,float),np.array(snaps)
def replay(meta):
    name=meta['name'];file=CACHE/(name+'.npz')
    if file.exists():return
    t=time.time()
    sim.AREA_DIR=AREAS
    z=np.load(OUT/(name+'.npz'));w=sim.load_window(name,meta['window'])
    amps=np.load(OUT/'radio'/(name+'.npy'))
    rec,scans=zip(*(trial(z,w,j,amp,meta['seed']*71+j) for j,amp in enumerate(amps)))
    np.savez_compressed(file,rec=rec,scans=scans)
    print(name,round(time.time()-t,1),flush=True)
if __name__=='__main__':
    CACHE.mkdir(exist_ok=True)
    rooms=read(OUT/'rooms.json')
    if '--one' in sys.argv:replay(rooms[0])
    else:
        import concurrent.futures as cf
        with cf.ProcessPoolExecutor(max_workers=4) as pool:
            work=[]
            for room in rooms:
                file=OUT/'radio'/(room['name']+'.npy')
                deadline=time.time()+140
                while not file.exists() or file.stat().st_size<1664128:
                    if time.time()>deadline:break
                    time.sleep(2)
                else:
                    work.append(pool.submit(replay,room))
                    for task in work:
                        if task.done():task.result()
                    continue
                break
            for task in work:task.result()

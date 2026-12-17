"""Post-evaluation only. Check the physical meaning of the proposed circle centres, with simulator truth."""
import numpy as np
from t3_audit import OUT,gp,read,save
from t3_more import MORE
from t3_rooms import AREAS

def run():
    results={}
    for tag,folder,manifest in [('main',AREAS,OUT/'new.json'),('repeat',MORE,MORE/'manifest.json')]:
        gp.sim.AREA_DIR=folder
        z=np.load(folder.parent/'predictions.npz' if tag=='main' else folder/'predictions.npz')
        rooms=read(manifest)
        if tag=='main':pred={k:z[k] for k in ['old_csi','map','x']}
        else:pred=dict(zip(['old_nocsi','map','risk'],z['p']))
        ix=z['rows'][:,0] if tag=='main' else z['room']
        ok={k:[] for k in pred}
        for j,(name,r) in enumerate(rooms.items()):
            win=gp.sim.load_window(r['area'],r['plan']['window'])
            def check(pts):
                f=r['frame']
                world=(pts+[2,0])@np.array([f['u'],f['v']])+np.array(f['origin'])
                x,y=np.moveaxis(np.floor((world-win.origin)/win.res).astype(int),-1,0)
                h,w=win.floor.shape
                return (x>=0)&(y>=0)&(x<w)&(y<h)&win.floor[y.clip(0,h-1),x.clip(0,w-1)].astype(bool)
            assert check(z['target'][ix==j]).all()
            for k,a in pred.items():ok[k].append(check(a[ix==j]))
        results[tag]={k:np.concatenate(v).mean(0).tolist() for k,v in ok.items()}
    save(OUT/'floor_audit.json',results)
    print(results)

if __name__=='__main__':run()

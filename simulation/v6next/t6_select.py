"""Validation only. Lock the operational search policy before opening T6 test labels."""
from t6_train import *
from models.funnel import contains

def earlier(part):
    sys.path[:0]=[str(ROOT/'simulation'),str(ROOT/'simulation/robot_testing')]
    from t4_floor import Screen
    n=Screen()
    all_p=[]
    for meta in read(OUT/'rooms.json'):
        if meta['part']!=part:continue
        scans=np.load(OUT/'replay'/(meta['name']+'.npz'))['scans']
        x=torch.tensor(np.stack([ws.scan_map(d,0.) for d in scans.reshape(-1,360)]))
        b,g=n.encode(x)
        all_p.append(np.array([n.candidates(b,g,v)[0].numpy().reshape(10,9,3,2) for v in (0.,.45)]))
    return np.stack(all_p,1)

def clearance(d,p,part):
    sim.AREA_DIR=AREAS
    info=[]
    for i,m in enumerate(r for r in read(OUT/'rooms.json') if r['part']==part):
        win=sim.load_window(m['name'],m['window'])
        space=sim_clear(win)
        a,b=win.to_cell(p[i].reshape(-1,2)+d['robot'][i])
        ok=(a>=0)&(b>=0)&(a<space.shape[0])&(b<space.shape[1])
        ok[ok]=space[a[ok],b[ok]]>.30
        info.append(ok.reshape(p.shape[1:-1]))
    return np.stack(info)
def sim_clear(win):
    from scipy.ndimage import distance_transform_edt
    return distance_transform_edt(np.pad(win.floor&~win.occ,1))[1:-1,1:-1]*win.res

def metrics(d,p,part):
    e=err(p,d)[:,:6]
    return dict(first=(e[...,0]<2).mean(),best=(e.min(-1)<2).mean(),median=np.median(e[...,0]),
                clear=clearance(d,p,part)[:,:6].mean())
def utility(x):
    return x['first']+.5*x['best']+.2*x['clear']
def lock():
    d=data('val')
    w=torch.load(BUNDLE,map_location='cpu',weights_only=True)
    p,s=geometry(d,w['alpha'])
    if w['rerank']:p=ranked(d,p,s,w,d['x'])
    bank={'T6':p}
    for name,c in zip(['T3','T4'],earlier('val')):bank[name]=c
    table={name:metrics(d,c,'val') for name,c in bank.items()}
    pick=max(table,key=lambda k:utility(table[k]))
    info=dict(search=pick,table=table)
    print(info,flush=True)
    save(OUT/'policy.json',info)
if __name__=='__main__':lock()

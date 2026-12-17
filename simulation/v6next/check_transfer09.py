"""Independent geometry audit and post-evaluation consistency checks for T9."""
import json,sys
import numpy as np
from t9_data import w,OUT,BASE,digest

def geometry():
    all_rows=[(key,r) for key in ('train','map','val','test') for r in w.read(OUT/(key+'.json'))]
    for entry in ('digest','window_hash','seed','name'):
        assert len(set(r[entry] for _,r in all_rows))==len(all_rows)
    legacy=w.read(w.OUT/'rooms.json')
    for key in ('digest','seed'):
        assert not {r[key] for r in legacy}.intersection({r[key] for _,r in all_rows})
    report={}
    for key,r in all_rows:
        if key=='map':continue
        z=np.load(BASE/(r['name']+'.npz'))
        win=w.sim.load_window(r['name'],z['box'])
        assert r['window_hash']==digest(win.occ)
        assert np.allclose(w.lc.raycast(win,np.r_[z['s'],0.])[0],z['ranges'])
        assert np.linalg.norm(z['tx'][0]-z['tx'][1])>1.5
        paths=z['paths']
        assert paths.shape==(10,400,2)
        speed=100*np.linalg.norm(np.diff(paths,axis=1),axis=-1)
        assert speed.min()>.549 and speed.max()<.901
        # Every point against all finite beam segments. A circle is seen if the distance
        # to the closest point on a segment is smaller than its radius.
        dirs=w.lc.beam_dirs(0.)
        obs=0
        for p in paths:
            u=p-z['s']
            scalar=u@dirs.T
            proj=np.clip(scalar,.12,z['ranges'])
            d2=(u*u).sum(1)[:,None]-2*scalar*proj+proj**2
            obs+=int((d2<.36**2).any(1).sum())
        walls,furn=w.sim.scene_boxes(win)
        q=paths.reshape(-1,2)
        bad=np.zeros(len(q),bool)
        for c,size in walls+furn:
            bad |= (np.abs(q-c)<np.asarray(size)/2+np.array([.225,.12])).all(1)
        dist=np.linalg.norm(q-z['s'],axis=1)
        stats=report.setdefault(key,dict(buildings=0,packets=0,seen=0,body_intersections=0))
        stats['buildings']+=1
        stats['packets']+=len(q)
        stats['seen']+=obs
        stats['body_intersections']+=int(bad.sum())
    report['unique_buildings']=len(all_rows)
    print(report)
    (OUT/'geometry.json').write_text(json.dumps(report,indent=2))

def model_check():
    import torch
    import t9_search as s
    import t9_fusion as f
    import t9_eval as ev
    torch.set_num_threads(2)
    lock=w.read(OUT/'lock.json')
    assert ev.fingerprint()==lock['files']
    res=w.read(OUT/'test_results.json')
    z=np.load(OUT/'predictions.npz')
    y,tx=z['y'],z['tx']
    assert len(y)==480
    for method in ('legacy','scan','context','plain','near','empty'):
        picks=z[method]
        assert (np.diff(np.sort(picks,axis=1),axis=1)>0).all()
        d=np.linalg.norm(s.XY[picks]-y[:,None],axis=-1)
        for k,hit in [('first',d[:,0]<2),('coverage',d.min(1)<2)]:
            score=np.mean([hit[y[:,1]>0].mean(),hit[y[:,1]<=0].mean()])
            assert abs(res['models'][method][k]-score)<1.e-6
    # Compare public inference with saved predictions, using only the scan, Tx and amplitude.
    c,empty,t,_=f.radio('test','cpu')
    x=f.observed(c,empty,torch.Generator().manual_seed(81051)).flatten(0,1)
    cfg=lock['settings']['near']
    nets=f.load('near',cfg['step'],'cpu')
    p=s.load('cpu')
    worst=0.
    for j in range(0,len(y),20):
        im=torch.tensor(z['scan_image'][j//20])[None].expand(20,-1,-1,-1)
        picks,prob,near=f.infer(p,nets,im,x[j:j+20],torch.tensor(tx[j:j+20]),cfg['gain'])
        assert np.allclose(picks.numpy(),s.XY[z['near'][j:j+20]])
        assert torch.allclose(prob.sum(1),torch.ones(20))
        worst=max(worst,float(abs(near-torch.tensor(z['near_logit'][j:j+20]).sigmoid()).max()))
    assert worst<1.e-4
    print('Predictions, model lock, 480 deployment-input replays verified. Near probability drift',worst)

if __name__=='__main__':
    if sys.argv[1]=='geometry':geometry()
    else:model_check()

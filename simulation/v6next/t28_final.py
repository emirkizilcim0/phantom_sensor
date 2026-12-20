"""Joint sector and subcell recommendations. Validation-only operating choice."""
from t28_micro import *
from t25_eval import metrics,stats
from t26_sectors import verify

def decode(x,p,ids):
    policy=t.w.read(OUT/'choice.json')['policy']
    z,trained=infer(x)
    posterior=trained*(1-policy[0])+p*policy[0]
    baseline=reference(x,ids)
    budget=area(baseline)
    batch=choices(z,posterior,ids,budget)
    q,sector=decide(policy[1:],batch,ids)
    return q,sector

def local_candidates(scan,q,sector):
    # Pixel centers on a 15 cm map. Slot 0 is the original (unshifted) point.
    prob=fine(scan)
    centers=XY[q[:,0].numpy()].astype(float)
    offsets=(np.arange(10)-4.5)*.15
    delta=np.stack(np.meshgrid(offsets,offsets),-1).reshape(-1,2)
    pts=centers[:,None]+delta
    ii=np.rint(pts/.15+47.5).astype(int)
    inside=((ii>=0)&(ii<96)).all(2)
    j,i=ii.clip(0,95).transpose(2,0,1)
    value=prob[np.arange(len(q))[:,None],i,j]
    v0=value[:,np.linalg.norm(delta,axis=1)<.11].mean(1)
    keep=covered(np.repeat(sector,len(delta),axis=0),pts.reshape(-1,2)).reshape(len(q),-1)
    assert covered(sector,centers).all()
    valid=keep&inside
    # Never collapse the other alternatives into the refined center.
    valid&=(np.linalg.norm(pts[:,:,None]-XY[q[:,1:].numpy()][:,None],axis=-1)>.59).all(2)
    return np.concatenate([centers[:,None],pts],1),np.column_stack([v0,np.where(valid,value,-1.)])

def refine(candidates,cfg):
    points,safe=candidates
    threshold,penalty,minimum=cfg
    distance=np.linalg.norm(points-points[:,:1],axis=-1)
    value=safe-penalty*distance
    value[:,0]+=minimum
    i=np.arange(len(points))
    chosen=np.where(safe[:,0]<threshold,value.argmax(1),0)
    return points[i,chosen],safe[i,chosen]

def truth_maps(base,rows):
    maps=[]
    for row in rows:
        with np.load(base/(row['name']+'.npz')) as b:
            maps.append(tuple(b[k] for k in ('origin','res','clear','s')))
    return maps

def check_points(maps,pts):
    result=[]
    for j,(origin,res,clear,s0) in enumerate(maps):
        x,y=np.floor((pts[8*j:8*j+8]+s0-origin)/res).astype(int).T
        h,w=clear.shape
        valid=(x>=0)&(x<w)&(y>=0)&(y<h)
        valid[valid]=clear[y[valid],x[valid]]>.30
        result.append(valid)
    return np.concatenate(result)

def point_metrics(q,point,y,ok,valid):
    locations=XY[q].astype(float)
    locations[:,0]=point
    d=np.linalg.norm(locations-y[:,None],axis=-1)
    v=ok[np.arange(len(q))[:,None],q].copy()
    v[:,0]=valid
    e=d[:,0]
    return dict(valid=valid,first=e<2,within1=e<1,valid_hit=(e<2)&valid,any3=d.min(1)<2,
                clear_hit=((d<2)&v).any(1),median=e,p90=e,over6=e>6)

def select():
    assert not (OUT/'final.json').exists()
    x,ids,y,ok,hard,p=data('val')
    q,sector=decode(x,p,ids)
    scan=old.old('val')[0].repeat_interleave(8,0)
    assert torch.allclose(scan.flatten(2),x[:,20:26],atol=.001)
    cand=local_candidates(scan,q,sector)
    maps=truth_maps(tf.BASE,t.w.read(tf.OUT/'val.json'))
    ok=ok.numpy();y=y.numpy().astype(float)
    j=ids.numpy()[:,0]
    baseline=stats(point_metrics(ids.numpy(),XY[j].astype(float),y,ok,ok[np.arange(len(j)),j]))
    trials=[]
    for threshold in (.45,.6,.75,.9,1.):
        for penalty in (.05,.12,.25,.4,.65):
            for minimum in (0.,.025,.06,.1,.15):
                cfg=[threshold,penalty,minimum]
                pt,_=refine(cand,cfg)
                valid=check_points(maps,pt)
                m=stats(point_metrics(q.numpy(),pt,y,ok,valid))
                gain=np.array([m[k]-baseline[k] for k in ('valid','valid_hit','first','within1','any3','clear_hit','over6','median','p90')])*[1,1,1,1,1,1,-1,-1,-1]
                value=(gain+2*np.minimum(gain,0))@np.array([5,2,4,1,3,1,3,.25,.25])
                passed=(gain[0]>=.03 and min(gain[[2,4,6,7,8]])>=0)
                trials.append((passed,value,cfg,m))
    passed,value,cfg,m=max(trials,key=lambda v:(v[0],v[1]))
    print(passed,cfg,m,flush=True)
    save('final.json',dict(policy=cfg,validation_pass=bool(passed),scores=m))
if __name__=='__main__':
    torch.set_num_threads(3);select()

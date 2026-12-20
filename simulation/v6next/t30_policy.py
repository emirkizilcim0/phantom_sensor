"""Choose wide switches on development validation alone."""
from t30_fit import *
from t25_eval import stats,metrics
from t28_final import point_metrics

def signals(pred):
    far,close,joint,safe,near,err,rescue,harm,hit,miss,gain,loss,better=np.moveaxis(pred,-1,0)
    diff=lambda a:a-a[:,:,:1]
    reduction=.55*(-diff(far))+.45*diff(rescue-harm)
    hitgain=.55*diff(close)+.45*diff(hit-miss)
    clearhit=.55*diff(joint)+.45*diff(gain-loss)
    aux=.4*hitgain+.4*clearhit+.15*diff(safe)+.05*diff(near)
    quality=.5*(-diff(err))+.5*diff(better)
    return dict(tail=reduction.mean(0),hits=hitgain.mean(0),joint=clearhit.mean(0),
                valid=diff(safe).mean(0),aux=aux.mean(0),dist=quality.mean(0),
                std=reduction.std(0),votes=(reduction>0).sum(0))

def reorder(ids,first):
    # Keep the incumbent as an alternative when the switch overlaps a backup.
    # An exact match is always a permutation. Otherwise replace slot one.
    gap=np.linalg.norm(XY[first,None].astype(float)-XY[ids[:,1:]],axis=2)
    moved=first!=ids[:,0]
    replace=np.where(moved&(gap.min(1)<1.8),gap.argmin(1)+1,0)
    q=ids.copy()
    q[np.arange(len(q)),replace]=ids[:,0]
    q[:,0]=first
    assert (np.diff(np.sort(q,axis=1),axis=1)>0).all()
    return q

def choose(d,sig,cfg):
    weight,margin,limit,uncertainty=cfg[:4]
    floor=cfg[4] if len(cfg)>4 else -1.
    advantage=sig['tail']+.25*sig['dist']+weight*sig['aux']-uncertainty*sig['std']
    ok=d['allowed']&(sig['votes']>=4)&(sig['tail']>margin)
    ok&=(sig['hits']>=-limit)&(sig['joint']>=-limit)&(sig['valid']>=max(-limit,floor))
    score=np.where(ok,advantage,-np.inf)
    score[:,0]=margin
    i=np.arange(len(score));j=score.argmax(1)
    first=d['candidates'][i,j]
    q=reorder(d['ids'],first)
    return q,sig['tail'][i,j]

def scores(q,y,ok):
    return point_metrics(q,XY[q[:,0]].astype(float),y,ok,ok[np.arange(len(q)),q[:,0]])

def select():
    assert not (OUT/'choice.json').exists()
    d=development('val')
    baseline=stats(scores(d['ids'],d['y'],d['ok']))
    selected=dict(baseline=baseline)
    for kind in ('full','scan'):
        trials=[];seen=set()
        sig=signals(infer(d,kind))
        for weight in (.5,1.5,3.):
            for margin in (.015,.06,.12):
                for limit in (.04,.10,.20):
                    for uncertainty in (.5,1.5):
                        cfg=[weight,margin,limit,uncertainty]
                        q,risk=choose(d,sig,cfg)
                        moved=q[:,0]!=d['ids'][:,0]
                        if q.tobytes() in seen or moved.sum()<4:continue
                        seen.add(q.tobytes())
                        m=stats(scores(q,d['y'],d['ok']))
                        gains=np.array([m[k]-baseline[k] for k in ('over6','first','any3','valid_hit','valid','median','p90')])*[-1,1,1,1,1,-1,-1]
                        ok=bool(gains[0]>=.02 and min(gains)>=0)
                        score=float((gains+1.5*np.minimum(0,gains))@np.array([6,2,2,2,1,.1,.2]))
                        trials.append(dict(policy=cfg,eligible=ok,score=score,moves=int(moved.sum()),metrics=m))
        best=max(trials,key=lambda r:(r['eligible'],r['score'],-r['moves']))
        print(kind,baseline,best,len(trials))
        selected[kind]=best
        save(kind+'_validation.json',trials)
    save('choice.json',selected)
if __name__=='__main__':
    torch.set_num_threads(2);select()

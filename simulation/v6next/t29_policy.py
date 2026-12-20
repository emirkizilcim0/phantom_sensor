"""Constrained deployment operating point, chosen before fresh test evaluation."""
from t29_fit import *
from t25_eval import stats

def signals(d,pred):
    joint,safe,hit,far,near,dist,unique,win,lose,win_h,lose_h,win_s,lose_s=np.moveaxis(pred,-1,0)
    diff=lambda v:v-v[:,:,:1]
    # Average direct and paired estimates. Subtract predicted gains at zero displacement.
    benefit=.65*diff(joint)+.35*diff(win-lose)
    recall=.65*diff(hit)+.35*diff(win_h-lose_h)
    clear=.65*diff(safe)+.35*diff(win_s-lose_s)
    shift=np.linalg.norm(d['points']-d['points'][:,:1],axis=-1)
    tail=diff(far)+.25*diff(dist)
    return dict(joint=benefit.mean(0),close=recall.mean(0),clear=clear.mean(0),
                risk=tail.mean(0),unique=diff(unique).mean(0),
                uncertainty=benefit.std(0),shift=shift,agree=(benefit>0).sum(0))

def choose(d,sig,policy):
    radius,margin,caution,priority=policy
    score=sig['joint']+.35*sig['close']+.25*sig['unique']+priority*sig['clear']-.4*sig['risk']
    score-=caution*sig['uncertainty']+.008*sig['shift']
    ok=d['allowed']&(sig['shift']<=radius+1e-6)&(sig['agree']>=4)&(sig['joint']>margin)
    ok&=(sig['close']>=-.025)&(sig['clear']>=-.03)&(sig['risk']<=.035)
    value=np.where(ok,score,-np.inf)
    value[:,0]=margin
    return value.argmax(1)

def metrics(d,idx):
    i=np.arange(len(idx))
    return point_metrics(d['ids'],d['points'][i,idx],d['y'],d['ok'],d['valid'][i,idx])

def select():
    assert not (OUT/'choice.json').exists()
    d=development('val')
    pred=infer(d)
    sig=signals(d,pred)
    old=metrics(d,np.zeros(len(d['y']),int))
    base=stats(old)
    trials=[];seen=set()
    for radius in (.61,1.21,2.41):
        for margin in (.005,.02,.04):
            for caution in (.5,1.5):
                for priority in (.1,.5):
                    cfg=[radius,margin,caution,priority]
                    j=choose(d,sig,cfg)
                    if j.tobytes() in seen or not j.any():continue
                    seen.add(j.tobytes())
                    new=metrics(d,j);m=stats(new)
                    gains=np.array([m[k]-base[k] for k in ('valid_hit','valid','first','any3','clear_hit','within1','over6','median','p90')])*[1,1,1,1,1,1,-1,-1,-1]
                    ok=bool(gains[0]>=.02 and gains[[1,2,3,6,7,8]].min()>=0)
                    value=float((gains+np.minimum(0,gains)*2)@np.array([6.,1.,2.,2.,1.,.5,2.,.12,.15]))
                    trials.append(dict(policy=cfg,eligible=ok,score=value,moves=int((j>0).sum()),metrics=m))
    best=max(trials,key=lambda r:(r['eligible'],r['score'],-r['moves']))
    print(base,best,len(trials))
    save('choice.json',dict(baseline=base,**best))
    save('validation_grid.json',trials)
if __name__=='__main__':
    torch.set_num_threads(2);select()

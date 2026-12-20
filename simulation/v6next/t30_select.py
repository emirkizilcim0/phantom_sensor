"""Pick one rule per model using development only, discounting the best building."""
from t30_policy import *
from itertools import product

def cross_predictions(kind):
    bags=[]
    for k in range(4):
        with np.load(OUT/f'cv_{kind}_{k}.npz') as z:bags.append(dict(z))
    i=np.concatenate([a['index'] for a in bags])
    assert np.array_equal(np.sort(i),np.arange(len(i)))
    return np.concatenate([a['pred'] for a in bags],1)[:,i.argsort()]

def pick():
    assert not (OUT/'selected.json').exists()
    groups=[development(k) for k in ('train','val')]
    y,ok,ids=[np.concatenate([d[k] for d in groups]) for k in ('y','ok','ids')]
    baseline=scores(ids,y,ok)
    settings={}
    for kind in ('full','scan'):
        sg=[signals(cross_predictions(kind)),signals(infer(groups[1],kind))]
        trials=[];seen=set()
        for cfg in product((.5,1.5,3.),(.015,.06,.12),(.04,.10,.20),(.5,1.5),(-1.,0.,.05)):
            q=np.concatenate([choose(d,s,cfg)[0] for d,s in zip(groups,sg)])
            moved=q[:,0]!=ids[:,0]
            rooms=moved.reshape(-1,8).any(1).sum()
            if q.tobytes() in seen or moved.sum()<16 or rooms<8:continue
            seen.add(q.tobytes())
            a=scores(q,y,ok)
            keys=('over6','first','any3','valid_hit','valid')
            changes=np.stack([a[k].astype(int)-baseline[k].astype(int) for k in keys],1)*[-1,1,1,1,1]
            room=changes.reshape(-1,8,len(keys)).sum(1)
            total=room.sum(0)
            weight=np.array([6,2,2,2,1])
            adjust=total-room[(room@weight).argmax()]
            dm=np.median(baseline['median'])-np.median(a['median'])
            dp=np.percentile(baseline['p90'],90)-np.percentile(a['p90'],90)
            value=((adjust+np.minimum(0,adjust)*1.5)@weight)/len(q)+.1*dm+.2*dp
            ok_gate=bool(total[0]>=.02*len(q) and total.min()>=0 and min(dm,dp)>=0)
            trials.append(dict(policy=cfg,eligible=ok_gate,score=value,moves=int(moved.sum()),rooms=int(rooms),
                               net=total.tolist(),discounted=adjust.tolist(),metrics=stats(a)))
        best=max(trials,key=lambda a:(a['eligible'],a['score'],-a['moves']))
        settings[kind]=best
        q,_=choose(groups[1],sg[1],best['policy'])
        best['validation']=stats(scores(q,groups[1]['y'],groups[1]['ok']))
        save(kind+'_selection.json',trials)
        print(kind,len(trials),best)
    save('selected.json',settings)
if __name__=='__main__':
    torch.set_num_threads(3);pick()

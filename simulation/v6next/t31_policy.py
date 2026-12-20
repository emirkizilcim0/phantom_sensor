"""Estimate the incremental value of observing a new four-second radio window."""
from t31_correct import *
from t28_final import point_metrics
from t25_eval import stats
from t17_eval import stat

def outcomes(pred,truth):
    ids=pred['ids'];ok=truth['ok'];xy=XY[ids[:,0]].astype(float)
    assert inside(pred['fs'],xy).all()
    labels=truth['end']
    a=point_metrics(ids,xy,labels,ok,ok[np.arange(len(ids)),ids[:,0]])
    a['funnel']=inside(pred['fs'],labels)
    return a

def mixed(a,b,take):
    return {k:np.where(take.reshape(-1,*([1]*(x.ndim-1))),b[k],x) for k,x in a.items()}

def select_correction(pre,truth,r,opts):
    # Train folds only. Choose one common correction rule for both listening actions.
    base=stats(outcomes(pre,truth))
    trials=[]
    for switch in (0.,.02,.06):
        for minimum in (.0,.015,.04):
            for penalty in (.15,.6,1.2):
                cfg=[switch,minimum,penalty]
                m=[stats(outcomes(decide(op,r,cfg),truth)) for op in opts]
                def value(a):
                    delta=np.array([a[k]-base[k] for k in ['funnel','first','valid_hit','valid','any3','over6','median']])*[1,1,1,1,1,-1,-1]
                    return (delta+np.minimum(delta,0))@np.array([6,2,2,1,1,2,.15])
                trials.append(dict(policy=cfg,value=float(np.mean(list(map(value,m)))),estimates=m))
    best=max(trials,key=lambda item:item['value'])
    save('correction.json',dict(baseline=base,selected=best,grid=trials))
    return best['policy']

def policy_features(pre,feat,r,forecast,proposals):
    # Only three-listen inputs, plus the skip-branch forecast computed before the decision.
    small,_=summarize(pre)
    p=proposals['mass']
    context=np.column_stack([r,p,p[:,2]-p[:,0],proposals['quality'],
                             forecast.max((1,2)),np.sum(forecast*np.log(forecast.clip(1e-10)),(1,2)),
                             np.abs(forecast-pre['p']).sum((1,2))])
    base=torch.tensor(context).float()
    return [base,torch.cat([base,small,feat.flatten(1)],1)]

def advantage(states,x):
    z=ensemble(states,x)
    return .7*(z[:,0]-z[:,1])+.3*(z[:,2]-z[:,3])

def fit():
    assert not (OUT/'policy.pt').exists()
    cache=[]
    for part in ('train','val'):
        pre=dev_cache(part,'pre');truth=dev_cache(part,'labels')
        z,_=observed(part)
        if part=='train':
            r=np.load(OUT/'risk_cross.npy')
            forecasts=cross()
        else:
            r=risk(pre,z['feat'])
            st=torch.load(OUT/'correct.pt',map_location='cpu',weights_only=True)
            forecasts=(posterior(st,tensors(pre)),posterior(st,tensors(pre,dev_cache(part,'post'))))
        opts=[proposed(pre,f) for f in forecasts]
        if part=='train':cfg=select_correction(pre,truth,r,opts)
        feats=policy_features(pre,z['feat'],r,forecasts[0],opts[0])
        skip,listen=[decide(op,r,cfg) for op in opts]
        a,b=[outcomes(h,truth) for h in (skip,listen)]
        yes=b['funnel'];no=a['funnel']
        print(part,'no, yes, rescued, harmed',no.sum(),yes.sum(),(yes&~no).sum(),(no&~yes).sum(),flush=True)
        cache.append(dict(feats=feats,skip=skip,listen=listen,a=a,b=b,truth=truth,
                          labels=torch.tensor(np.stack([yes&~no,no&~yes,yes,no],1)).float()))
    tr,v=cache
    # Hyperparameters chosen on validation only. The saved threshold applies to each future walk independently.
    trials=[];members=[]
    for j in (0,1):
        for steps in (45,120,240):
            states=[train_net(tr['feats'][j],tr['labels'],3500+k,steps,width=16) for k in range(6)]
            value=advantage(states,v['feats'][j])
            for rate in (.25,.40):
                cut=float(np.quantile(value,1-rate))
                action=value>cut
                gain=v['b']['funnel'].astype(float)-v['a']['funnel']
                # Discount favorable concentration within one building.
                net=(gain*(action-action.mean())).reshape(-1,8).sum(1)
                result=stats(outcomes(mixed(v['skip'],v['listen'],action),v['truth']))
                score=(net.sum()-.5*net.max())/len(gain)+.3*result['funnel']+.1*result['first']-.1*result['over6']
                trials.append(dict(index=j,steps=steps,rate=rate,threshold=cut,score=score,metrics=result,
                                   listens=int(action.sum()),gain_over_random=float(net.mean()/8)))
                members.append(states)
    i=max(range(len(trials)),key=lambda i:trials[i]['score'])
    selected=trials[i]
    torch.save(dict(states=members[i],index=selected['index'],threshold=selected['threshold']),OUT/'policy.pt')
    save('policy.json',dict(correction=cfg,selection=selected,trials=trials,
                            val_skip=stats(v['a']),val_listen=stats(v['b'])))
    print(cfg,selected)

def plan(pre,feat):
    r=risk(pre,feat)
    cfg=t.w.read(OUT/'policy.json')['correction']
    weights=torch.load(OUT/'correct.pt',weights_only=True,map_location='cpu')
    forecast=posterior(weights,tensors(pre))
    op=proposed(pre,forecast)
    skip=decide(op,r,cfg)
    policy=torch.load(OUT/'policy.pt',weights_only=True,map_location='cpu')
    features=policy_features(pre,feat,r,forecast,op)[policy['index']]
    score=advantage(policy['states'],features)
    return r,score,score>policy['threshold'],skip

def listen(pre,r,post):
    cfg=t.w.read(OUT/'policy.json')['correction']
    weights=torch.load(OUT/'correct.pt',weights_only=True,map_location='cpu')
    p=posterior(weights,tensors(pre,post))
    return decide(proposed(pre,p),r,cfg)

if __name__=='__main__':
    torch.set_num_threads(3);fit()

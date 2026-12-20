"""Miss detector candidates using only three-stop confidence, disagreement and spatial scores."""
from t31_miss import *

def evidence(pre,radio):
    small,full=summarize(pre)
    return [small[:,:1],small[:,:7],small,torch.cat([small,radio.flatten(1)],1),full]

def train():
    assert not (OUT/'risk.pt').exists()
    sets=[]
    for part in ('train','val'):
        pre=dev_cache(part,'pre')
        z,_=observed(part)
        y=~inside(pre['fs'],dev_cache(part,'labels')['now'])
        sets.append((evidence(pre,z['feat']),y))
    (x,y),(v,w)=sets
    labels=torch.tensor(y[:,None]).float()
    trials=[];all_states=[];forecasts=[]
    for j in range(len(x)):
        steps=[120,80,35,50,35][j]
        oof=np.full(len(y),np.nan)
        for k in range(4):
            tr,va=fold(k)
            states=[train_net(x[j][tr],labels[tr],3160+k*5+a,steps) for a in range(4)]
            oof[va]=ensemble(states,x[j][va])[:,0]
        assert np.isfinite(oof).all()
        states=[train_net(x[j],labels,3100+a,steps) for a in range(5)]
        val=ensemble(states,v[j])[:,0]
        a=report(y,oof);b=report(w,val)
        score=.6*(a['auc']-a['brier'])+.4*(b['auc']-b['brier'])
        trials.append(dict(index=j,steps=steps,cross=a,validation=b,score=score))
        print(j,a['auc'],b['auc'],score,flush=True)
        all_states.append(states);forecasts.append(oof)
    best=max(trials,key=lambda r:r['score'])['index']
    torch.save(dict(index=best,states=all_states[best]),OUT/'risk.pt')
    np.save(OUT/'risk_cross.npy',forecasts[best])
    save('risk_val.json',dict(selected=best,trials=trials))

def risk(pre,feat):
    cfg=torch.load(OUT/'risk.pt',weights_only=True,map_location='cpu')
    return ensemble(cfg['states'],evidence(pre,feat)[cfg['index']])[:,0]

if __name__=='__main__':
    torch.set_num_threads(2);train()

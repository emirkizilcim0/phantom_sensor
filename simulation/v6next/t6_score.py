"""Paired T6 stationary replay. Summarize by independent layout, never by packet."""
from t6_select import *
import json
from sklearn.metrics import roc_auc_score

def interval(delta):
    rng=np.random.default_rng(696)
    per=delta.reshape(len(delta),-1).mean(1)
    boot=per[rng.integers(len(per),size=(5000,len(per)))].mean(1)
    return [float(delta.mean()),*np.percentile(boot,[2.5,97.5]).tolist()]

def report(part):
    policy=read(OUT/'policy.json')['search']
    w=torch.load(BUNDLE,map_location='cpu',weights_only=True)
    d=data(part)
    p,s=geometry(d,w['alpha'])
    chosen=ranked(d,p,s,w,d['x'])
    ctrl=np.mean([(err(ranked(d,p,s,w,shuffle(d['x'],i)),d)[:,:6,:,0]<2)
                  for i in range(1,6)],axis=0)
    loc={'T6':metrics(d,p,part),'ranked':metrics(d,chosen,part)}
    loc['paired_rank_minus_shuffle']=interval((err(chosen,d)[:,:6,:,0]<2)-ctrl)
    loc['shuffled']=ctrl.mean()
    prop=chosen if w['rerank'] else p
    for tag,q in zip(['T3','T4'],earlier(part)):
        loc[tag]=metrics(d,q,part)
        if policy==tag:prop=q
    base=d['base']
    e=err(prop,d)
    base_error=np.linalg.norm(base[...,8:10]-d['y'],axis=-1)
    heat=d['heat'].reshape(*e.shape[:-1],-1)
    funnel=np.zeros(e.shape[:-1],bool)
    widths=[]
    for idx in np.ndindex(funnel.shape):
        f=ws.sector(heat[idx],prop[idx][0])
        funnel[idx]=contains(f,[0,0],d['y'][idx])
        if idx[1]<6:widths.append(f['width_deg'])
    results={'policy':policy,'rooms':len(e),'spatial':loc,'width':np.mean(widths)}
    proba=scores(d,w)
    alarm=proba[w['head']]>=w['threshold']
    guard='--guard' in sys.argv
    if guard:
        g=torch.load(OUT/'interference.pt',map_location='cpu',weights_only=True)
        net=ws.load_heads(g['models'])
        ok=[]
        for m in read(OUT/'rooms.json'):
            if m['part']!=part:continue
            a=windows(np.load(OUT/'radio'/(m['name']+'.npy'))).reshape(-1,400,52)
            ok.append(ws.score(net,ws.spectrum(a)).reshape(10,9)<g['threshold'])
        alarm=alarm&np.stack(ok)
    old=base[...,5]>0
    visible=old&(base[...,10]>=.5)
    confirmed=visible&(base[...,6]>0)
    recent=np.maximum.accumulate(confirmed&np.pad(confirmed[:,:,:-1],((0,0),(0,0),(1,0))),axis=2)
    active=(~recent)&(~visible)&(base[...,5]<=1)&(old|(alarm&w['assist']))
    alt=ws.alternatives(prop,base[...,8:10])
    output=np.where(old[...,None,None],alt,prop)
    adjusted=err(output,d)
    new_sector=funnel.copy()
    for idx in zip(*np.where(active&old)):
        new_sector[idx]=contains(ws.sector(heat[idx],output[idx][0]),[0,0],d['y'][idx])
    combined=old|active
    real=np.where(active,adjusted[...,0],base_error)
    yes=occupancy(d)
    results['auc']={k:roc_auc_score(yes.ravel(),v.ravel()) for k,v in
                    dict(**proba,classic=base[...,3],presence=base[...,2],legacy_wifi=base[...,1]).items()}
    results['device_wifi_auc']=roc_auc_score(np.repeat(yes[:,None],2,axis=1).ravel(),
                                               ws.score(ws.load_heads(w['wifi']),d['dev']).ravel())
    results['assist_threshold']=w['threshold']
    for tag,k in [('end',-1),('first',0),('rolling',slice(None))]:
        h=np.s_[:,:6,k];empty=np.s_[:,7:,k];vis=np.s_[:,6,k]
        q={}
        for name,a in [('classic',old),('presence',base[...,2]>=.5),('assistant',alarm),('combined',combined)]:
            q[name]=dict(hidden=a[h].mean(),empty=a[empty].mean(),visible=a[vis].mean())
        q['loc']={}
        for name,b in [('classic',base_error),('search',e[...,0]),('best3',e.min(-1))]:
            x=b[h]
            q['loc'][name]=dict(median=np.median(x),p90=np.percentile(x,90),one=(x<1).mean(),two=(x<2).mean())
        q['loc']['first_vs_classic']=interval((e[h][...,0]<2)*1.-(base_error[h]<2))
        q['loc']['visible_median']=np.median(real[vis])
        q['loc']['visible_old_median']=np.median(base_error[vis])
        q['hidden_gain']=interval(combined[h]*1.-old[h])
        q['integrated']={}
        for name,det,dist,fn in [('classic',old,base_error,base[...,12]),
                              ('combined',combined,real,np.where(active,new_sector,base[...,12]))]:
            q['integrated'][name]=dict(first=((dist[h]<2)&det[h]).mean(),funnel=fn[h].mean(),
                                       best3=(det[h]&(np.where(active[h],adjusted[h].min(-1),dist[h])<2)).mean() if name=='combined' else None)
        q['integrated']['paired_first_gain']=interval(((real[h]<2)&combined[h])*1.-((base_error[h]<2)&old[h]))
        q['integrated']['paired_sector_gain']=interval(np.where(active[h],new_sector[h],base[h][...,12])-base[h][...,12])
        results[tag]=q
    results['any_false_alarm']={k:a[:,7:].any(2).mean() for k,a in [('classic',old),('combined',combined)]}
    results['sector_if_occupied']=funnel[:,:6].mean()
    save(OUT/(part+('_final.json' if guard else '_integrated.json')),results)
    print(json.dumps(results['end'],indent=1))
if __name__=='__main__':report(sys.argv[1])

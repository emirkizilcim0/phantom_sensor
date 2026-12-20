"""Select operating points using validation labels only."""
import torch
from torch.nn import functional as F
from t24_fit import OUT,tf,t,old,save,load,predict
from t17_eval import measure,stat

def pack(items):
    return (torch.cat([a[0] for a in items]),torch.cat([a[1]['T19'] for a in items]),
            torch.cat([a[1]['raw19'].float() for a in items],1),
            torch.tensor([a[2]=='matched' for a in items]).repeat_interleave(8))

def score(ids,y,valid):
    d=(t.GRID[ids]-y[:,None]).norm(dim=-1).numpy()
    ok=valid.gather(1,ids).numpy()
    r=measure(d,ok,ok)
    del r['connected']
    return {k:float(stat(k,v)) for k,v in r.items()}

def summary(ids,y,labels,kind):
    return {k:score(ids[sel],y[sel],labels[sel,1]) for k,sel in [('ordinary',~kind),('matched',kind),('all',kind==kind)]}

def evidence(raw,prob,alpha):
    # Neural coverage kernel, learned feasibility and T19 local hit/risk heads.
    border,clear=prob.unbind(1)
    safe=border.lerp(clear,alpha).clamp_min(1e-5)
    dec=tf.stack()['dec']
    mass=dec.cover(raw[0].softmax(-1)*safe).clamp_min(1e-8)
    value=mass.log()+.3*F.logsigmoid(raw[2])-2*(raw[3].sigmoid()+.25*raw[5])-.3*raw[4].sigmoid()
    return safe,value

def change(ids,safe,value,policy):
    mode,alpha,cut,weight=policy
    scores=value+weight*safe.log()
    first=ids[:,0]
    alt=scores.gather(1,ids).argmax(1)
    order=torch.arange(3).expand_as(ids).clone()
    order.scatter_(1,alt[:,None],-1)
    ranked=ids.gather(1,order.argsort(1))
    weak=safe.gather(1,ids)<cut
    if mode=='replace':
        # Substitute only the first weak center, keeping both other regions.
        # Exclude near duplicates via the existing learned coverage decoder.
        dec=tf.stack()['dec']
        reserved=torch.zeros_like(safe).scatter_(1,ids[:,1:],1.)
        occupied=dec.cover(reserved)>.5
        candidate=scores.masked_fill(occupied,-torch.inf).scatter_(1,ids[:,1:],-torch.inf).argmax(1)
        better=scores.gather(1,candidate[:,None])>scores.gather(1,ranked[:,:1])
        replacement=torch.cat([candidate[:,None],ids[:,1:]],1)
        ranked=torch.where(better,replacement,ranked)
    result=torch.where(weak[:,:1],ranked,ids)
    assert (result.sort(1).values.diff(dim=1)>0).all()
    return result

def apply(ids,raw,prob,cfg):
    return change(ids,*evidence(raw,prob,cfg[1]),cfg)

def loss(r):
    return r['p90']+8*r['over6']+.4*r['median']-3*r['first']-2*r['any3']-2*r['clear_hit']-r['valid']

@torch.no_grad()
def choose():
    assert not (OUT/'lock.json').exists()
    scans,labels,items=old('val')
    y,ids,raw,kind=pack(items)
    w=labels.repeat_interleave(8,0).bool()
    base=summary(ids,y,w,kind)
    choice={}
    history=[]
    for radial in (False,True):
        p=predict(load(OUT/'weights.pt'),scans,radial).repeat_interleave(8,0)
        for alpha in (0.,.35,.7):
            e=evidence(raw,p,alpha)
            for mode in ('rank','replace'):
                for cut in (.15,.3,.45,.6):
                    for weight in (.4,1.,2.):
                        cfg=(mode,alpha,cut,weight)
                        a=change(ids,*e,cfg)
                        result=summary(a,y,w,kind)
                        changes=int((a[:,0]!=ids[:,0]).sum())
                        r=result['ordinary'];b=base['ordinary']
                        hard=result['matched'];control=base['matched']
                        eligible=(r['over6']<b['over6'] and r['p90']<=b['p90'] and r['median']<=b['median']
                                  and all(r[k]>=b[k] for k in ('within1','first','any3','clear_hit','valid'))
                                  and hard['over6']<=control['over6'] and hard['first']>=control['first']
                                  and hard['any3']>=control['any3'])
                        history.append(dict(radial=radial,policy=cfg,scores=result,changes=changes,eligible=eligible,
                                            cost=loss(result['all'])+.5*loss(r)))
    for name in ('rank','replace','radial'):
        trials=[h for h in history if h['radial']==(name=='radial') and (name=='radial' or h['policy'][0]==name)]
        choice[name]=min(trials,key=lambda h:(not h['eligible'],h['cost'],h['changes']))
    choice['primary']=min(('rank','replace'),key=lambda k:(not choice[k]['eligible'],choice[k]['cost']))
    choice['baseline']=base
    save('choice.json',choice);save('trials.json',history)
    print('primary',choice['primary'])
    for k in ('baseline','rank','replace','radial'):
        r=choice[k]
        print(k,r.get('policy'),r.get('eligible'),r.get('changes'))
        for part,v in r.get('scores',r).items():
            print(part,*[round(v[x],3) for x in ('p90','over6','first','any3','clear_hit','median','within1','valid')])

if __name__=='__main__':
    torch.set_num_threads(3)
    choose()

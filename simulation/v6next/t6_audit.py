"""Audit hidden status at replay timestamps and the extent of actually displayed fresh sectors."""
from t6_select import *
from t6_walk import N,lc

def audit():
    checks=hits=0
    for meta in read(OUT/'rooms.json')+read(OUT/'device_rooms.json'):
        z=np.load(OUT/(meta['name']+'.npz'))
        for xyz in z['walk'][:6]:
            delta=np.diff(xyz,axis=0,append=xyz[-1:])
            hd=np.arctan2(delta[:,1],delta[:,0])
            ph=np.cumsum(np.linalg.norm(delta,axis=1))*2*np.pi/1.2
            for k in np.r_[np.arange(0,N,100/5.5).astype(int),N]:
                checks+=1
                for centre,r in sim.leg_circles(xyz[k],hd[k],ph[k]):
                    f=z['robot']-centre
                    b=lc.beam_dirs(0.)@f
                    disc=b*b-f@f+r*r
                    t=-b-np.sqrt(disc.clip(0))
                    if ((disc>0)&(t>.12)&(t<z['ranges'])).any():
                        hits+=1;break
    print('scans',checks,'hits',hits,flush=True)
    d=data('test')
    w=torch.load(BUNDLE,map_location='cpu',weights_only=True)
    assert read(OUT/'policy.json')['search']=='T4' and w['head']=='wifi'
    p=earlier('test')[1]
    b=d['base']
    g=torch.load(OUT/'interference.pt',map_location='cpu',weights_only=True)
    ok=[]
    for m in read(OUT/'rooms.json'):
        if m['part']=='test':
            a=windows(np.load(OUT/'radio'/(m['name']+'.npy'))).reshape(-1,400,52)
            ok.append(ws.score(ws.load_heads(g['models']),ws.spectrum(a)).reshape(10,9)<g['threshold'])
    old=b[...,5]>0
    vis=old&(b[...,10]>=.5)
    conf=vis&(b[...,6]>0)
    recent=np.maximum.accumulate(conf&np.pad(conf[:,:,:-1],((0,0),(0,0),(1,0))),axis=2)
    alert=(scores(d,w)['wifi']>=w['threshold'])&np.stack(ok)
    active=(~vis)&(~recent)&(b[...,5]<=1)&(old|alert)
    output=np.where(old[...,None,None],ws.alternatives(p,b[...,8:10]),p)
    validity=clearance(d,output,'test')[:,:6][active[:,:6]]
    heat=d['heat'].reshape(*active.shape,-1)
    widths=[];areas=[];contained=[]
    for idx in zip(*np.where(active[:,:6])):
        f=ws.sector(heat[idx],output[idx][0])
        widths.append(f['width_deg'])
        areas.append(np.pi*f['width_deg']/360*(f['far']**2-f['near']**2))
        contained.append(contains(f,[0,0],d['y'][idx]))
    result=dict(scans=checks,visible_hits=hits,active=len(widths),width_median=np.median(widths),
                width_at_cap=(np.array(widths)>=149.999).mean(),median_area=np.median(areas),
                conditional_containment=np.mean(contained),clear_centres=validity.mean(),
                first_clear=validity[:,0].mean())
    print(result)
    save(OUT/'audit.json',result)
if __name__=='__main__':audit()

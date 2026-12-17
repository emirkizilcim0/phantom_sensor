"""One four-second hidden listen. Conditional localization only. No installation or automatic policy changes."""
from t7_paths import *
from t6_train import ws,train,torch,read,save
from models.funnel import contains
from t4_floor import Screen
torch.set_num_threads(2)

RULES="""Freeze before computing results. 24 T6 training and 8 validation buildings. Twelve new test buildings.
Six hidden walks per station, one 4 s window ending at t=8. Fixed Tx and stationary Rx. Current position means last
packet at t=7.99. Input is amplitude alone plus a single simulated scan with range noise and registered Tx.
One shared candidate scorer with region geometry alone or with motion descriptors, three seeds. Rank T4 regions.
Wi-Fi passes only with >=5 pp within 2 m over the strongest of T4, geometry scorer and all five within-room
shifts averaged, paired building-bootstrap lower 95% endpoint above zero and no median error regression.
Separate funnel on T4 first region, T6 density. Pick narrowest cap among 90/105/120/135/150 retaining coverage
within 5 points of 150 on validation. Test success needs <=5 points coverage loss and >=15% area reduction.
No promotion if signal convergence or physical credibility is unresolved. This is a conditional search benchmark.
"""
def load(rooms):
    screen=Screen();net=ws.load_search()
    series=[]
    for m in rooms:
        name=m['name']
        path=BASE/f'field_{name}_r{RAYS}_50_1_0.npz'
        z=np.load(ROOT/m['source']/(name+'.npz'))
        q=np.load(path)
        rng=np.random.default_rng(707685+m['seed'])
        d=w.lc.to_rplidar(z['ranges'])[1]
        d=np.where(d>0,d+rng.normal(0,10,360),0)
        img=torch.tensor(ws.scan_map(d,0)[None])
        heat=ws.spatial(net,img.numpy())[0][0]
        p,s=screen.candidates(*screen.encode(img),.45)
        fields=q['field'];static=q['background']
        amp=abs(static+fields)
        # Receiver simulation only. A calibration trace is never passed to the learned models.
        obs=abs(amp+rng.normal(0,.02*abs(static).mean(),amp.shape)).astype('f')
        x=np.concatenate([ws.describe(obs),ws.spectrum(obs)],1)
        level=20*np.log10(np.maximum(1e-12,np.linalg.norm(fields.reshape(6,-1),axis=1)/(20*np.linalg.norm(static))))
        series.append(dict(p=p.numpy()[0],s=s.numpy()[0],h=heat,x=x,level=level,
                           tx=z['tx']-z['robot'],y=z['walk'][:6,799]-z['robot']))
    return {k:np.stack([r[k] for r in series]) for k in series[0]}

def features(a,rf,shift=0):
    x=np.roll(a['x'],shift,axis=1)
    p=np.broadcast_to(a['p'][:,None],(len(x),6,3,2))
    return ws.ranking_features(x if rf else x[:,:,:0],p,a['tx'][:,None],np.broadcast_to(a['s'][:,None],p.shape[:-1]))
def errors(a):
    return np.linalg.norm(a['p'][:,None]-a['y'][:,:,None],axis=-1)
def area_stats(a,cap):
    hits=[];area=[]
    for heat,p,truth in zip(a['h'],a['p'],a['y']):
        f=ws.sector(heat,p[0])
        f['width_deg']=min(cap,f['width_deg'])
        area.append(np.pi*f['width_deg']/360*(f['far']**2-f['near']**2))
        hits.append([contains(f,[0,0],v) for v in truth])
    return dict(coverage=np.mean(hits),mean_area=np.mean(area),degrees=cap),np.mean(hits,1)
def ci(x):
    q=np.random.default_rng(745).integers(len(x),size=(5000,len(x)))
    return np.percentile(x[q].mean(1),[2.5,97.5]).tolist()
def score(a,models,cap):
    e=errors(a);res={};rooms={}
    def put(name,dist):
        res[name]=dict(median=np.median(dist),within2=(dist<2).mean(),within1=(dist<1).mean())
        rooms[name]=(dist<2).mean(-1)
    put('T4',e[...,0]);put('best_of_three',e.min(-1))
    for key,net in models.items():
        for i in range(6 if key=='wifi' else 1):
            z=ws.score(net,features(a,key=='wifi',i))
            dist=np.take_along_axis(e,z.argmax(-1)[...,None],-1)[...,0]
            if not i:put(key,dist)
            else:rooms['shuffle'+str(i)]=(dist<2).mean(1)
    rooms['shuffle']=np.stack([rooms['shuffle'+str(i)] for i in range(1,6)]).mean(0)
    null=max(['T4','geometry','shuffle'],key=lambda k:rooms[k].mean())
    gain=rooms['wifi']-rooms[null]
    res.update(shuffle=rooms['shuffle'].mean(),best_control=null,gain=gain.mean(),interval=ci(gain),
               wifi_vs_shuffled_ci=ci(rooms['wifi']-rooms['shuffle']),median_body_db=np.median(a['level']))
    f,b=area_stats(a,150)
    g,c=area_stats(a,cap)
    res.update(original=f,narrow=g,coverage_gain_ci=ci(c-b),area_reduction=1-g['mean_area']/f['mean_area'])
    res['wifi_pass']=bool(gain.mean()>=.05 and ci(gain)[0]>0 and res['wifi']['median']<=min(res[k]['median'] for k in ('geometry','T4')))
    res['narrow_pass']=bool((c-b).mean()>=-.05 and res['area_reduction']>=.15)
    return res
def main():
    design=BASE/'rules.txt'
    if not design.exists():design.write_text(RULES)
    assert design.read_text()==RULES
    rooms=init()
    def partition(tag):
        subset=[m for m in rooms if m['part']==tag]
        for m in subset:
            until=time.time()+150
            while not (BASE/f"field_{m['name']}_r{RAYS}_50_1_0.npz").exists():
                if time.time()>until:raise TimeoutError(m['name'])
                time.sleep(1)
        return load(subset)
    ck=BASE/'models.pt'
    if not ck.exists():
        a=partition('train')
        states={k:train(features(a,k=='wifi'),errors(a)<2) for k in ('wifi','geometry')}
        torch.save(states,ck)
    models={k:ws.load_heads(v) for k,v in torch.load(ck,weights_only=True,map_location='cpu').items()}
    val=BASE/'validation.json'
    if not val.exists():
        b=partition('val')
        caps=[area_stats(b,t)[0] for t in (90,105,120,135,150)]
        cap=next(f['degrees'] for f in caps if f['coverage']>=caps[-1]['coverage']-.05)
        save(val,dict(caps=caps,selection=cap,metrics=score(b,models,cap)))
    cap=read(val)['selection']
    print('Selected cap',cap,flush=True)
    test=BASE/'test.json'
    if not test.exists():save(test,score(partition('test'),models,cap))
    print(read(test))
if __name__=='__main__':main()

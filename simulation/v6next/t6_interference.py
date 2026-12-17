"""Train only on training renders. The final device check uses six independent extra layouts."""
from t6_train import *

def dataset(part):
    groups=[]
    for m in read(OUT/('device_rooms.json' if part=='device' else 'rooms.json')):
        if m['part']!=part:continue
        a=np.load(OUT/'radio'/(m['name']+'.npy'))
        rng=np.random.default_rng(m['seed']+9761)
        tests=[a]
        for kind in DEVICE_KINDS:
            mod=[]
            for j in range(10):
                q=make_device(rng,kind)
                q['depth']=.1
                mod.append(device_modulation(q,800))
            tests.append(a*np.stack(mod))
        groups.append(np.stack([ws.spectrum(windows(z).reshape(-1,400,52)).reshape(10,9,-1) for z in tests]))
        if part!='train':
            yield groups[-1],np.stack([features(z) for z in tests])
        else:yield groups[-1],None

def evaluate(part,guard,wifi,threshold):
    v,x=(np.stack(t) for t in zip(*dataset(part)))
    p=ws.score(guard,v)
    if threshold is None:
        # Bound lost clean checks on validation (<=1%). Clear trial coverage has priority.
        threshold=max(.5,float(np.quantile(p[:,0],.99)))
    raw=ws.score(wifi,x)>=.5
    allow=p<threshold
    y=raw&allow
    d=dict(buildings=len(p),threshold=threshold,clean_hidden_before=raw[:,0,:6].mean(),
           clean_hidden_after=y[:,0,:6].mean(),clean_false=y[:,0,7:].mean(),
           noisy_false_before=raw[:,1:,7:].mean(),noisy_false_after=y[:,1:,7:].mean(),
           noisy_hidden_before=raw[:,1:,:6].mean(),noisy_hidden_after=y[:,1:,:6].mean(),
           device_rejection=(~allow[:,1:]).mean(),clear_rejection=(~allow[:,0]).mean(),
           max_stop_false=y[:,1:,7:].any(-1).mean())
    print(d,flush=True)
    return d
def main():
    wifi=ws.load_heads(torch.load(BUNDLE,map_location='cpu',weights_only=True)['wifi'])
    file=OUT/'interference.pt'
    if not file.exists():
        a=np.stack([t[0] for t in dataset('train')])
        states=train(a,np.broadcast_to((np.arange(5)>0)[None,:,None,None],a.shape[:-1]))
        d=evaluate('val',ws.load_heads(states),wifi,None)
        ok=bool(d['noisy_false_after']<=.05 and d['clean_hidden_after']>=d['clean_hidden_before']-.02)
        save(OUT/'interference_val.json',dict(d,adopt=ok))
        assert ok
        with file.open('xb') as f:torch.save(dict(models=states,threshold=d['threshold']),f)
    if '--check' in sys.argv:
        w=torch.load(file,map_location='cpu',weights_only=True)
        for part in ('test','device'):
            summary=evaluate(part,ws.load_heads(w['models']),wifi,w['threshold'])
            save(OUT/('interference_'+part+'.json'),summary)
if __name__=='__main__':main()

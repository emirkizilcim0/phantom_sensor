"""Descriptive bottlenecks only. No model fitting or threshold selection."""
from audit import *
from t31_eval import before,extra,updated,proposed,posterior,tensors,inside

@torch.no_grad()
def diagnose(part):
    with np.load(OUT/(part+'_predictions.npz')) as pred:d=dict(pred)
    z,_=observed(part)
    pre=before(z,part)
    states=torch.load(OUT/'correct.pt',map_location='cpu',weights_only=True)
    new=extra(part,z)
    p=posterior(states,tensors(pre))
    q=posterior(states,tensors(pre,updated(z,new,np.arange(len(p)))))
    swap=tuple(v[d['donor']] for v in new)
    control=posterior(states,tensors(pre,updated(z,swap,np.arange(len(p)))))
    y=d['end']
    base=inside(pre['fs'],y)
    a,w,lo,hi=pre['fs'].T
    r=norm(y)
    angle=abs(np.angle(np.exp(1j*(np.arctan2(y[:,1],y[:,0])-a))))>np.deg2rad(w*.5)
    radial=(r<lo)|(r>hi)
    assert np.array_equal(~base,angle|radial)
    count=lambda a:int(a.sum())
    result=dict(outside=count(~base),angle_only=count(angle&~radial),range_only=count(radial&~angle),
                both=count(radial&angle),changed_mass_median=float(np.median(abs(p-q).sum((1,2))*.5)),
                swap_mass_median=float(np.median(abs(control-q).sum((1,2))*.5)))
    for key,prob in [('skip',p),('always',q)]:
        bank=proposed(pre,prob)
        anchored,free=[inside(bank['sectors'][:,j],y) for j in (1,2)]
        actual=inside(d[key+'_fs'],y)
        result[key]=dict(anchored_only=count(anchored&~free&~base),free_only=count(free&~anchored&~base),
                         either=count((anchored|free)&~base),neither=count(~anchored&~free&~base),
                         rescued=count(~base&actual),harmed=count(base&~actual))
    return result

if __name__=='__main__':
    torch.set_num_threads(3)
    results={p:diagnose(p) for p in sys.argv[1:]}
    print(results)
    for part,result in results.items():(OUT/(part+'_diagnosis.json')).write_text(json.dumps(result,indent=2))

"""B3 varies respiration without changing the standing neutral H4-PO surface."""
import numpy as np
from t3_audit import OUT,save
import t2_body as B

def segments(dl=None):
    parts=B.H.body_model("parts",dl=dl)
    p,n,a=parts[0]
    front=(n[:,1]>.2)&(p[:,2]>=.92)&(p[:,2]<1.45)
    idx=[~front,front&(p[:,2]>=1.15),front&(p[:,2]<1.15)]
    assert (np.sum(idx,axis=0)==1).all()
    back,chest,abd=[(p[t],n[t],a[t]) for t in idx]
    return [*parts[1:],back], [chest,abd]


def main():
    rigid,ch=segments()
    test=B.validate((rigid,ch))
    test['convergence']=B.convergence(lambda dl: sum(segments(dl),[]))
    test['G4']=B.g4_inroom((rigid,ch))
    test['groups']=[sum(len(p[0]) for p in g) for g in [rigid,ch[:1],ch[1:]]]
    h=B.h4po_parts()
    r0=np.array([0.,0.,1.10])
    tx=np.array([2.,2.,1.3])
    rx=np.array([-1.,3.,.8])
    t=np.arange(0.,10.,.1)
    diff=[]
    for yaw in np.linspace(0,2*np.pi,12,endpoint=False):
        axis=np.array([-np.sin(yaw),np.cos(yaw),0])
        step=.004*np.sin(2*np.pi*.3*t[:,None])*axis
        ref=B.term(h[0],tx,rx,r0,yaw)
        v=sum(B.term(g,tx,rx,r0,yaw) for g in [rigid,ch])
        diff.append(float(abs(v-ref)/max(abs(ref),1e-20)))
        body=B.term(rigid,tx,rx,r0,yaw)+B.term(ch[:1],tx,rx,r0,yaw,step)+B.term(ch[1:],tx,rx,r0,yaw,.7*step)
        assert np.isfinite(body).all()
    test['neutral_max_rel']=max(diff)
    test['passed_relative']=bool(test['G2_pass'] and test['G3_pass'] and test['convergence']<=1
        and test['G4']<=14.02122 and test['breathing_step_p95_dB_per_5cm']<=2 and max(diff)<1e-6)
    print(test)
    save(OUT/'body.json',test)


if __name__=='__main__':
    main()

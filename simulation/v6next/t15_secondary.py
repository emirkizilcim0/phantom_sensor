"""Pre-test sensitivity analysis with the frozen primary network."""
import sys,hashlib
from pathlib import Path
import torch
import numpy as np
import t15_fit as f
from t15_eval import evaluate
from t15_fit import OUT,t

def lock():
    files=[Path(__file__),OUT/'secondary_settings.json',OUT/'SECONDARY.md',OUT/'lock.json']
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}

@torch.no_grad()
def main(stage):
    assert f.hashes()==t.w.read(OUT/'lock.json')
    states=torch.load(OUT/'risk.pt',weights_only=True,map_location='cpu')
    if stage=='fit':
        assert not (OUT/'test.json').exists()
        z=f.data('val')
        raw=f.ensemble(states,f.features(z)[0])
        dec=t.ts.load_decoder()
        trials=[]
        for clearance in (.2,.4,.65,.9,1.2,1.5):
            for risk in (.1,.3,.6,1.,1.5):
                idx,p,s=f.decide(raw,dec,(clearance,risk))
                a,_=t.measure(idx,z)
                utility=5*a['first']+6*a['any3']+5*a['clear_hit']+2*a['valid']-.45*a['p90']-2*a['over6']
                trials.append((utility,(clearance,risk),s,a))
        _,params,risk,metrics=max(trials,key=lambda x:x[0])
        f.save('secondary_settings.json',dict(params=params,risk_quartiles=np.quantile(risk,[.25,.5,.75]).tolist()))
        f.save('secondary_val.json',metrics)
        f.save('secondary_lock.json',lock())
        print(params,metrics)
    elif stage=='test':
        assert lock()==t.w.read(OUT/'secondary_lock.json')
        assert not (OUT/'secondary_report.json').exists()
        report,arrays=evaluate(f.data('test'),states,t.w.read(OUT/'secondary_settings.json'))
        f.save('secondary_report.json',report)
        np.savez_compressed(OUT/'secondary_predictions.npz',**arrays)
        print(report['scores']['T15'])
if __name__=='__main__':
    torch.set_num_threads(3)
    main(sys.argv[1])

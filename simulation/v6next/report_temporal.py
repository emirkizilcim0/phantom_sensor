"""Read-only aggregation of Transfer 11 scores. No training, no test selection."""
import csv,json,shutil
from pathlib import Path
import numpy as np
import torch
import t11_train as tr
from t11_train import OUT,w,ts,ws
from models import funnel
D=Path(__file__).resolve().parents[2]/'docs/reports/t11_2026-12-17'

def replay():
    torch.set_num_threads(2)
    assert tr.hashes()==w.read(OUT/'lock.json')
    saved=np.load(OUT/'test_predictions.npz')
    # Check three complete timelines from each building, including an empty draw.
    locator=ts.StoppedSearch('temporal')
    single=ts.StoppedSearch('t10')
    passes=0;error=0.
    for i,r in enumerate(w.read(OUT/'test.json')):
        k=i%2
        m,x,tx,_=tr.render_input(r,k,0)
        for j in (0,6,15):
            locator.reset()
            for stop in range(400,801,50):
                q=locator.observe(m[None],x[j,stop-400:stop],tx)
            assert q['windows']==3
            drift=abs(q['activity']-saved['temporal_scores'][i*40+k*20+j])
            error=max(error,drift)
            assert drift<.0001
            if j<10:
                for key,result in [('temporal',q),('t10',single.observe(m[None],x[j,-400:],tx))]:
                    idx=i*20+k*10+j
                    assert np.allclose(result['centres'],ws.XY[saved[key][idx]])
                    sector=ws.sector(result['heat'],result['centres'][0])
                    assert funnel.contains(sector,np.zeros(2),result['centres'][0])
            passes+=1
    print('Rolling timeline checks',passes,'max drift',error)

def summarize():
    D.mkdir(exist_ok=True,parents=True)
    for fn in ('PLAN.md','lock.json','val_results.json','test_results.json','test_predictions.npz','test.json'):
        shutil.copyfile(OUT/fn,D/fn)
    test=np.load(OUT/'test_predictions.npz')
    val=np.load(OUT/'val_predictions.npz')
    results=w.read(OUT/'test_results.json')
    names=w.read(OUT/'test.json')
    runs=['t10','temporal','last','scan','shuffle']
    rows=[]
    for key in runs[:-1]:
        y=test['y']
        d=np.linalg.norm(ws.XY[test[key]]-y[:,None],axis=2)
        for field,hit in [('first',d[:,0]<2),('any',d.min(1)<2)]:
            score=np.mean([hit[y[:,1]>0].mean(),hit[y[:,1]<=0].mean()])
            assert np.isclose(results['results'][key][field],score)
        for i,r in enumerate(names):
            sel=slice(20*i,20*i+20)
            rows.append(dict(room=r['name'],method=key,first=int((d[sel,0]<2).sum()),any=int((d[sel].min(1)<2).sum()),
                             alert=int(test[key+'_alert'][sel].sum()),false_alert=int(test[key+'_empty_alert'][sel].sum()),
                             joint=int((test[key+'_alert'][sel]&(d[sel].min(1)<2)).sum()),
                             sector_hits=int(test[key+'_inside'][sel].sum()),median_m=float(np.median(d[sel,0]))))
    with (D/'buildings.csv').open('w',newline='') as file:
        wr=csv.DictWriter(file,fieldnames=rows[0].keys());wr.writeheader();wr.writerows(rows)
    operating={}
    for key in runs[:3]:
        # Same target false-alarm rate. Keep the actual deployment thresholds in the main table.
        v=val[key+'_scores'][~val['occupied']]
        threshold=float(np.quantile(v,.95,method='higher'))
        occupied=test['occupied']
        alert=(test[key+'_scores']>=threshold)&~test['blocked']
        d=np.linalg.norm(ws.XY[test[key]]-test['y'][:,None],axis=2)
        operating[key]=dict(threshold=threshold,recall=float(alert[occupied].mean()),fpr=float(alert[~occupied].mean()),
                            joint=float((alert[occupied]&(d.min(1)<2)).mean()))
    (D/'matched.json').write_text(json.dumps(operating,indent=2))
    print('Equal validation target',operating)
    print('Guard blocks',results['guard_occupied'],results['guard_empty'])
    print('temporal vs T10',results['temporal_minus']['t10'])
    print('temporal vs last',results['temporal_minus']['last'])
if __name__=='__main__':
    summarize()
    replay()

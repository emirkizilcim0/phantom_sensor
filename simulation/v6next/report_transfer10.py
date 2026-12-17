"""Verify saved T10 predictions, export the paired comparisons and a run record."""
import csv,shutil,json
import numpy as np
import torch
import t10_eval as e
from t10_model import OUT,OLD,w,s

torch.set_num_threads(3)
D=w.ROOT/'docs/reports/t10_2026-12-17'
D.mkdir(exist_ok=True,parents=True)
lock=w.read(OUT/'lock.json')
assert e.fingerprint()==lock['files']
r=w.read(OUT/'results.json')
z=np.load(OUT/'predictions.npz')
assert len(z['y'])==480
for file in ('test.json','results.json','PLAN.md','geometry.json','lock.json','validation.json','predictions.npz'):
    shutil.copyfile(OUT/file,D/file)
y=z['y']
side=y[:,1]>0
labels={'T9':'Previous fusion','T10':'Gated fusion','full':'Unrestricted radio','scan':'Scan only','no_tail':'No large-error penalty','gate_only':'Gate with original decoder','shuffle':'Shuffled radio'}
lines=[]
rows=[]
names=w.read(OUT/'test.json')
fields=['first','any','valid','first_clear','valid_hit','median','p90','severe']
for key,name in labels.items():
    metrics=r['methods'][key]
    lines.append('| '+name+' | '+' | '.join(f'{metrics[k]:.2f}' if k in ('median','p90') else f'{metrics[k]:.1%}' for k in fields)+' |')
    if key=='shuffle':continue
    picks=z[key]
    assert (np.diff(np.sort(picks,axis=1),axis=1)>0).all()
    d=np.linalg.norm(s.XY[picks]-y[:,None],axis=-1)
    ok=np.take_along_axis(z['ok'],picks,axis=1).astype(bool)
    for k,good in [('first',d[:,0]<2),('any',d.min(1)<2),('valid_hit',((d<2)&ok).any(1))]:
        assert np.isclose(metrics[k],(good[side].mean()+good[~side].mean())/2)
    assert np.isclose(metrics['valid'],ok.mean()) and np.isclose(metrics['p90'],np.percentile(d[:,0],90))
    for i,b in enumerate(names):
        ix=slice(20*i,20*i+20)
        rows.append(dict(room=b['name'],model=key,first=int((d[ix,0]<2).sum()),any=int((d[ix].min(1)<2).sum()),
                         clear=int(ok[ix].sum()),severe=int((d[ix,0]>6).sum()),median=float(np.median(d[ix,0]))))
with (D/'buildings.csv').open('w',newline='') as file:
    c=csv.DictWriter(file,fieldnames=rows[0])
    c.writeheader()
    c.writerows(rows)
tab=[]
for key in ('T9','full','scan','no_tail'):
    vals=[]
    for k in ('first','any','valid','valid_hit','p90','severe'):
        a,b,c=np.array(r['paired'][key][k])*(1 if k=='p90' else 100)
        vals.append(f'{a:+.2f} [{b:+.2f}, {c:+.2f}]')
    tab.append('| '+labels[key]+' | '+' | '.join(vals)+' |')
t=z['trust']
q=z['zero']
with (D/'STUDY.md').open('w',encoding='utf8') as file:
    file.write("""# Transfer 10 · Independent simulation test

17 December 2026 · [Protocol and validation decisions](PLAN.md) · [Checkpoint hashes](lock.json) · [Paired results](results.json) · [Building counts](buildings.csv) · [Predictions](predictions.npz)

## Test results

First and any refer to the centre of a 2 m search disc covering the person. Clear means the centre has more than 0.30 m of floor clearance. Clear hit means at least one of three centres satisfies both conditions. Hit rates balance signs of the lateral coordinate. Distances are first-choice errors in metres. Other rates are unweighted. Shuffled metrics average all nine cyclic reassignments within each building and transmitter placement.

| Method | First | Any | Clear | First clear | Clear hit | Median | P90 | Over 6 m |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
"""+'\n'.join(lines)+"""

## Gated fusion minus each comparison

Values are differences in percentage points except P90 in metres. Brackets give paired 95% intervals from 10,000 building resamples. Negative changes in P90 and errors over 6 m are favourable.

| Comparison | First | Any | Clear | Clear hit | P90 | Over 6 m |
|---|---:|---:|---:|---:|---:|---:|
"""+'\n'.join(tab)+f"""

## What changed

The previous radio and scan networks stayed frozen. Three small learned gates use the disagreement and confidence of those networks, their spatial predictions and transmitter distance from the robot. Training uses endpoint log loss and a continuous target for how much Wi-Fi reduces expected distance to the person. The gate attenuates the radio adjustment before selecting centres. Its weights are model decisions and do not measure the probability of a correct location.

The 10th, median and 90th percentile weights were {np.percentile(t,10):.2f}, {np.median(t):.2f} and {np.percentile(t,90):.2f}. On {int(q.sum())} observations with identical simulated occupied and empty amplitudes, mean weight was {t[q].mean():.2f}, compared with {t[~q].mean():.2f} elsewhere. This diagnostic uses simulator truth only for analysis.

The new standing networks use the spatial detail of the noisy scan to estimate centre clearance. A risk layer estimated from training offsets penalizes long distances on the first choice. Two preliminary decoders were evaluated only on validation. The final settings were clearance weight {lock['valid']} and risk weight {lock['penalty']}. The same settings were used on every fresh building.

## Scope

The gate trained on 24 new buildings with three noise draws. Clearance training used 160 additional buildings plus 184 earlier training layouts. Eight validation buildings determined settings. The [24 new buildings](test.json) were generated after locking the models. Occupancy hashes and window fingerprints were checked across splits, including rotations and reflections. Each test building supplied ten distinct hidden walks observed separately with two different transmitter placements. The 480 observations represent 240 walks in 24 independent buildings. No earlier test set was used for training.

One stopped receiver sees a noisy scan, the registered transmitter position and four seconds of amplitude. The [geometry audit](geometry.json) checked all 96,000 distinct test trajectory samples for LiDAR visibility and body intersections. No empty-room measurement or prior floor plan is supplied to the predictor. The same simplified Pygame radio simulation, wood-box person and assumed noise remain limitations. The test measures occupied, walking scenarios. It cannot establish hardware accuracy, presence false alarms, still-person tracking or navigability of a path to a centre.

## Reproduction

Models, protocols and archives are under slam_out/v6_next/transfer_10. Simulation caches are on D under kiroshi_cache/v6_next/transfer_10. The scripts in simulation/v6next are t10_data.py for generating layouts and renders, t10_model.py for training, t10_eval.py for locked evaluation, and report_transfer10.py for regenerating this record without new tests. The historical T9 checkpoints are also needed. Do not reuse the test buildings as fresh confirmation after changing the model.
""")
print(*lines[:4],*tab[:2],sep='\n')
print('weight unchanged vs changed',q.sum(),t[q].mean(),t[~q].mean())

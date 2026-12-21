"""Export aggregate statistics and supporting evidence, no checkpoints installed."""
from common import *
import shutil
D=ROOT/'docs/reports/orbit_presence_2026-12-21'
D.mkdir(parents=True,exist_ok=True)
scores=read(OUT/'scores.json')
sensitivity=read(OUT/'sensitivity.json')
def fmt(x):return f'{100*x[0]:.1f} [{100*x[1]:.1f}, {100*x[2]:.1f}]'
lines=['# Benchmark tables','',
       'Each table scores 192 occupied and 192 empty simulations in the same 24 layouts. Intervals are 95% paired whole-building bootstrap percentiles, 10,000 draws. Percentages use raw counts. Native means the installed detector threshold. Other thresholds were set from validation negatives. Trip uses any alert across stops for single-window models and one joint decision for B3c-12.','','The last columns require an alert and a fixed Orbit suggestion within 2 m at that time. Trip uses the final endpoint. A missed alert counts as a miss. These diagnostics omit live tracker overrides.']
for env,z in scores.items():
    lines.extend(['','## '+env,''])
    for k,group in z['groups'].items():
        lines.extend(['','### '+k,'','| Method | Detections | False alarms | Recall % [CI] | False alarms % [CI] | AUC | First hit % | Any hit % |','|---|---:|---:|---:|---:|---:|---:|---:|'])
        for n,r in group.items():
            lines.append(f"| {n} | {r['positive']} | {r['false']} | {fmt(r['recall'])} | {fmt(r['fpr'])} | {r['auc']:.3f} | {100*r['first2'][0]:.1f} | {100*r['any2'][0]:.1f} |")
        lines.extend(['','Recall advantage of '+('B3c-12' if k=='Trip' else 'B3c-4')+' in percentage points with paired 95% intervals',''])
        for n,v in z['paired'][k].items():lines.append(f'- Versus {n}  {fmt(v)}')
    lines.extend(['','Without gating, final Orbit first and any hit rates are '+fmt(z['orbit_ungated']['first2'])+' and '+fmt(z['orbit_ungated']['any2'])+' percent.'])
lines.extend(['','## Eight independent receiver-noise draws at the nominal level','','The building and walk samples stay fixed. These ranges measure receiver noise variability only. Stop refers to A.','','| Method | Mean recall % [min, max] | Mean false alarms % [min, max] |','|---|---:|---:|'])
for n in sensitivity[0]:
    a=np.array([v[n] for v in sensitivity])
    lines.append('| '+n+' | '+' | '.join(fmt([v.mean(),v.min(),v.max()]) for v in a.T)+' |')
(D/'TABLES.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
for name in ('scores.json','lock.json','test_lock.json','test.json','audit_test.json','sensitivity.json','primary_results.npz','noise_x1.5_results.npz','val_scores.npz','FROZEN_RULES.md'):
    shutil.copyfile(OUT/name,D/name)
assert hashes()==read(OUT/'lock.json')['inputs']

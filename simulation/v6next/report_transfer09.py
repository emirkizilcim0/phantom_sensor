"""Descriptive plots and tabulation from saved out-of-building predictions."""
import csv,json,shutil
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
from t9_data import OUT,ROOT,w
from models.walk_search import XY

D=ROOT/'docs/reports/t9_2026-12-17'
D.mkdir(exist_ok=True,parents=True)
for name in ('PLAN.md','test_results.json','validation.json','lock.json','geometry.json','test.json','predictions.npz'):
    shutil.copyfile(OUT/name,D/name)
r=w.read(OUT/'test_results.json')
z=np.load(OUT/'predictions.npz')
d={k:np.linalg.norm(XY[z[k]]-z['y'][:,None],axis=-1) for k in ('legacy','scan','near','plain','empty')}
room=z['building']
names=[r['name'] for r in w.read(OUT/'test.json')]
rows=[]
for i,name in enumerate(names):
    use=room==i
    for method,v in d.items():
        valid=np.take_along_axis(z['standing'],z[method],axis=1).astype(bool)
        a=v[use]
        rows.append(dict(building=name,model=method,n=len(a),first=int((a[:,0]<2).sum()),
                         any=int((a.min(1)<2).sum()),median=float(np.median(a)),
                         first_clear=int(valid[use,0].sum()),
                         any_clear_hit=int(((a<2)&valid[use]).any(1).sum())))
with (D/'buildings.csv').open('w',newline='') as file:
    c=csv.DictWriter(file,fieldnames=rows[0])
    c.writeheader()
    c.writerows(rows)

navy='#243952'
teal='#008579'
gray='#8696ad'
orange='#bd591d'
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,
                     'axes.labelcolor':navy,'axes.titlecolor':navy,'axes.titleweight':'bold'})
fig,ax=plt.subplots(1,2,figsize=(11.7,4.6),layout='constrained')
methods=[('legacy','Previous scan',gray),('scan','New scan',navy),('near','New scan + Wi-Fi',teal)]
for i,(key,label,color) in enumerate(methods):
    values=[r['models'][key][field] for field in ('first','coverage')]
    bars=ax[0].bar(np.arange(2)+(i-1)*.26,values,width=.245,label=label,color=color)
    ax[0].bar_label(bars,labels=[f'{v:.1%}' for v in values],fontsize=9,padding=3)
    ax[1].step(np.sort(d[key][:,0]),np.arange(1,len(room)+1)/len(room),color=color,label=label,linewidth=2)
ax[0].set(xticks=[0,1],xticklabels=['First region','Any of three'],ylim=(0,.88),title='Region centre within 2 m')
ax[0].legend(loc='upper left',frameon=False,ncol=1,fontsize=9)
ax[1].axvline(2,color=orange,ls='--',lw=1.2)
ax[1].set(xlabel='Error in metres',title='First-choice localization error',xlim=(0,12),ylim=(0,1.03))
ax[1].legend(loc='lower right',frameon=False)
for a in ax:
    a.yaxis.set_major_formatter(PercentFormatter(1))
    a.set_axisbelow(True)
    a.grid(axis='y',color='#e8edf2')
fig.suptitle('24 new buildings   /   240 walks observed twice, with a different transmitter each time',color=navy,weight='bold')
fig.supxlabel('Left: side-balanced hit rates. Right: cumulative fraction across 480 observations.',fontsize=9,color=navy)
fig.savefig(D/'localization.png',dpi=155)
plt.close(fig)
for k in d:
    print(k,'any clear hit',sum(u['any_clear_hit'] for u in rows if u['model']==k))
for j in ('first','any'):
    delta=np.array([v[j] for v in rows if v['model']=='near'])-np.array([v[j] for v in rows if v['model']=='scan'])
    print(j,'improved tied worse',(delta>0).sum(),(delta==0).sum(),(delta<0).sum())

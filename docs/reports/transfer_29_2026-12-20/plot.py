"""Regenerate the building-paired comparison from the two score files."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
HERE=Path(__file__).resolve().parent
OUT=HERE.parents[2]/'slam_out/v6_next/transfer_29'
fig=plt.figure(figsize=(11.5,6.0),facecolor='#F6F9FC')
ink='#142D45'
fig.text(.045,.90,'Transfer 29   /   Correcting the first point',size=21,weight='bold',color=ink)
fig.text(.045,.835,'Change from T24 with the T26 single funnel, in percentage points. Positive values favor Transfer 29.',size=11,color=ink)
keys=['valid','funnel','first','valid_hit','any3','over6']
labels=['Clearance > 30 cm','Walker in funnel','First point within 2 m','Clear and within 2 m','Any of three within 2 m','Errors > 6 m avoided']
def read(k):
    return json.loads((OUT/(k+'_report.json')).read_text())['delta']
values=np.array([[read(k)[key] for key in keys] for k in ['test','matched']])*100
values[:,-1]*=-1
values[:,-1,1:]=values[:,-1,1:][:,::-1].copy()
lo=min(-4,np.floor(values.min()/4)*4)
hi=max(4,np.ceil(values.max()/4)*4)
for j,(data,title,color) in enumerate(zip(values,['Ordinary   ·   36 buildings','Range-matched   ·   18 buildings'],['#006F68','#5140A6'])):
    ax=fig.add_axes([.234+.385*j,.19,.29,.53])
    ax.set_title(title,loc='left',fontsize=11.5,color=color,pad=13,weight='bold')
    ax.set_facecolor('white')
    ax.set_ylim(-.5,5.5)
    ax.set_xlim(lo,hi)
    ax.set_xticks(np.arange(lo,hi+1,4))
    ax.spines[:].set_visible(False)
    ax.tick_params(axis='both',colors=ink,length=0,pad=8)
    ax.set_yticks(range(6),labels[::-1] if j==0 else ['']*6)
    ax.grid(axis='x',color='#DCE5ED',linewidth=.8)
    ax.axvline(0,color=ink,lw=1)
    for y,(m,a,b) in enumerate(data[::-1]):
        ax.plot([a,b],[y,y],c=color,lw=2.2,solid_capstyle='round')
        ax.scatter([m],[y],color=color,edgecolor='white',s=73,zorder=4)
        ax.text(1.04,y,f'{m:+.1f}' if m else '0.0',color=color,va='center',weight='bold',transform=ax.get_yaxis_transform())
fig.text(.045,.056,'Dots show paired changes. Bars show 95% intervals from 5,000 building resamples. Each building contributes eight hidden walks.',color=ink,size=10)
fig.savefig(HERE/'comparison.png',dpi=135)

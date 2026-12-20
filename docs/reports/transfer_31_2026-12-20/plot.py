"""Regenerate the paired coverage and proposal opportunity figure."""
from pathlib import Path
import json,numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
OUT=HERE.parents[2]/'slam_out/v6_next/transfer_31'
def read(name):return json.loads((OUT/(name+'.json')).read_text())
ink='#142d46';teal='#08796d';red='#ad4224';muted='#46627d'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,
                     'axes.labelcolor':ink,'xtick.color':muted,'ytick.color':ink})
fig,(ax,bx)=plt.subplots(1,2,figsize=(11,5.2),gridspec_kw={'width_ratios':[1.55,1]})
fig.subplots_adjust(left=.22,right=.96,top=.75,bottom=.23,wspace=.33)
fig.text(.035,.908,'Transfer 31    /    Can a fourth listen rescue a missed walker?',weight='bold',fontsize=17)
fig.text(.035,.842,'432 unseen walks across 54 simulated buildings    •    One funnel per walk    •    Evaluated at 24.24 seconds',color=muted)
labels=[]
for split,group,shift,color in [('test','Ordinary',4,ink),('matched','Matched',0,teal)]:
    row=read(split+'_report')
    for i,(base,control) in enumerate([('keep','original funnel'),('skip','skip fourth listen'),('random','random listen')]):
        v,l,h=100*np.array(row['policy_minus_random'] if base=='random' else row['changes']['policy-'+base]['funnel'])
        y=shift+2-i
        ax.plot([l,h],[y,y],lw=2,color=color)
        ax.scatter(v,y,s=48,color=color,zorder=4,edgecolor='white')
        labels.append((y,group+' vs '+control))
ax.set_yticks(*zip(*labels))
ax.axvline(0,color=muted,linestyle='--',lw=1.2)
ax.set_xlabel('Difference in coverage (percentage points)',labelpad=10)
ax.set_title('Learned policy minus each comparison',loc='left',weight='bold',fontsize=11,pad=12)
ax.set_ylim(-.6,6.6)
ax.grid(axis='x',alpha=.16)
d=read('test_diagnosis')
m=read('test_report')
vals=[d['outside'],d['always']['either'],d['always']['rescued'],m['changes']['policy-keep']['rescued']]
for j,(label,k,col) in enumerate(zip(['Original misses','Either replacement could cover','Always listening rescued','Policy rescued'],vals,[ink,muted,teal,teal])):
    y=3-j
    bx.barh(y,k,height=.29,color=col)
    bx.text(0,y+.25,label,fontsize=9)
    bx.text(k+2,y,str(k),va='center',weight='bold')
bx.set_ylim(-.45,3.7);bx.set_xlim(0,max(vals)*1.18);bx.set_xticks([]);bx.set_yticks([])
bx.set_title('Ordinary walks  /  rescue counts',loc='left',weight='bold',fontsize=11,pad=12)
for a in (ax,bx):
    for s in a.spines.values():s.set_visible(False)
    a.tick_params(length=0,pad=6)
fig.text(.035,.062,'Lines show 95% building bootstrap intervals. The two replacements use fresh Wi-Fi. Rescue counts exclude newly introduced misses.',fontsize=9,color=muted)
fig.savefig(HERE/'comparison.png',dpi=160)

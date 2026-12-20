"""Generate the Transfer 20 report figure from saved results."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[2]
out=root/'slam_out/v6_next/transfer_20'
docs=root/'docs/reports/transfer_20_2026-12-19'
docs.mkdir(parents=True,exist_ok=True)
report=json.loads((out/'test_report.json').read_text())
fallback=json.loads((out/'fallback_test.json').read_text())
fig,axes=plt.subplots(1,3,figsize=(10,3.8))
fig.subplots_adjust(left=.135,right=.975,bottom=.21,top=.66,wspace=.28)
fig.text(.04,.89,'Transfer 20    /    Direction under matched distances',fontsize=16,weight='bold',color='#173346')
fig.text(.04,.78,'32 unseen simulated buildings  •  256 walks  •  L-shaped route  •  one hidden walker',fontsize=11,color='#495971')
names=['Transfer 19','Transfer 20','Fallback','Map only']
vals=[report['scores']['bend'][k] for k in ('T19','T20')]+[fallback['scores'],report['scores']['bend']['T14map']]
for i,(ax,k,title) in enumerate(zip(axes,['first','any3','over6'],['First within 2 m','Any of three within 2 m','First misses over 6 m'])):
    v=np.array([r[k] for r in vals])*100
    ax.barh(range(4),v,color=['#416691','#09836c','#bc681d','#778597'],height=.65)
    ax.set_yticks(range(4),names if i==0 else ['']*4)
    ax.invert_yaxis()
    ax.set_title(title,loc='left',fontsize=10,weight='bold')
    ax.set_xlim(0,85)
    ax.set_xticks([0,20,40,60,80])
    ax.tick_params(length=0,labelsize=9)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='x',alpha=.2)
    for j,x in enumerate(v):ax.text(x+1,j,f'{x:.1f}%',va='center',fontsize=9)
fig.text(.04,.055,'Each walk has a partner at a similar distance from both transmitter and receiver. Lower is better for misses.',fontsize=9)
fig.savefig(docs/'tradeoff.png',dpi=170)

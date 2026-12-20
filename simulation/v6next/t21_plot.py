"""Plot locked test results without selecting any examples."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[2]
out=root/'slam_out/v6_next/transfer_21'
docs=root/'docs/reports/transfer_21_2026-12-19'
docs.mkdir(parents=True,exist_ok=True)
fig,ax=plt.subplots(1,2,figsize=(10,4))
fig.subplots_adjust(wspace=.28,top=.74,bottom=.24,left=.085,right=.96)
fig.text(.055,.9,'Transfer 21    /    Confidence and large misses',size=16,weight='bold',color='#183346')
fig.text(.055,.82,'Observed fraction of first guesses more than 6 m away, grouped by predicted risk',size=11)
for a,k,title in zip(ax,['test','matched'],['48 standard buildings','16 matched buildings']):
    r=json.loads((out/(k+'_report.json')).read_text())
    forecast,actual=np.array(r['risk']['quartiles']).T*100
    a.bar(range(4),actual,width=.65,color='#127d79',label='Observed')
    a.plot(range(4),forecast,'o--',color='#ae4b14',label='Predicted')
    a.set_ylim(0,100)
    a.set_xticks(range(4),['Lowest','2','3','Highest'])
    a.set_title(title,loc='left',size=11,weight='bold')
    a.set_axisbelow(True)
    a.grid(axis='y',alpha=.18)
    a.spines[:].set_visible(False)
    a.tick_params(length=0)
    a.set_ylabel('Miss rate (%)')
    for i,v in enumerate(actual):a.text(i,v+3,f'{v:.0f}%',ha='center',size=9)
fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
fig.savefig(docs/'confidence.png',dpi=160)

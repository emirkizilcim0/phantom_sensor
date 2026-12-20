"""Plot measured changes with paired building intervals."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[2]
report=json.loads((root/'slam_out/v6_next/transfer_22/test_report.json').read_text())
docs=root/'docs/reports/transfer_22_2026-12-19'
docs.mkdir(exist_ok=True,parents=True)
fig,ax=plt.subplots(figsize=(9,4.5))
fig.subplots_adjust(left=.38,bottom=.21,top=.72,right=.95)
fig.text(.045,.88,'Transfer 22    /    Does receiver motion improve direction?',size=15,weight='bold',color='#183346')
fig.text(.045,.785,'Change in predictions within 45°   •   256 simulated walks in 32 new buildings',size=11,color='#385366')
rows=[('motion','Moving vs stationary'),('mobile_swap','Moving vs early swap'),('stationary_swap','Stationary vs early swap'),('interaction','Difference in swap effects')]
ax.axvline(0,ls='--',color='#64748b',lw=1)
for j,(k,label) in enumerate(rows):
    x,l,h=[100*v for v in report['delta'][k]['within45']]
    ax.plot([l,h],[j,j],lw=2,color='#0e7972')
    ax.plot(x,j,'o',ms=8,color='#0e7972')
    ax.text(x,j-.18,f'{x:+.1f}',ha='center',size=10)
ax.set_ylim(3.55,-.6)
ax.set_yticks(range(4),[k[1] for k in rows])
ax.set_xlabel('Percentage points with 95% paired building intervals',labelpad=10)
ax.spines[:].set_visible(False)
ax.tick_params(length=0)
ax.grid(axis='x',alpha=.12)
fig.savefig(docs/'direction.png',dpi=165)

"""Plot held-out location errors from locked predictions, no model loading."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from t24_views import OUT,XY

def draw():
    dst=Path(__file__).resolve().parents[2]/'docs/reports/transfer_24_2026-12-19'
    dst.mkdir(exist_ok=True,parents=True)
    fig,axes=plt.subplots(1,2,figsize=(11,4.6),sharey=True)
    for ax,part,title in zip(axes,['test','matched'],['Ordinary walks','Distance-matched walks']):
        scores=json.loads((OUT/(part+'_report.json')).read_text())['scores']
        with np.load(OUT/(part+'_predictions.npz')) as a:
            for name,color in [('T19','#78559a'),('T24','#007767')]:
                e=np.sort(np.linalg.norm(XY[a[name+'_ids'][:,0]]-a['target'],axis=1))
                rate=scores[name]['over6']
                assert np.isclose(rate,(e>6).mean())
                ax.step(np.r_[0,e],100*(1-np.arange(len(e)+1)/len(e)),where='post',lw=2,
                        color=color,label=f'{name}    {rate:.1%} over 6 m')
        ax.axvline(6,color='#7c8894',ls='--',lw=1)
        ax.set(xlim=(0,13),ylim=(0,100),xticks=np.arange(0,13,2),xlabel='First-center error threshold (m)')
        ax.set_title(f'{title}  /  {len(e)//8} buildings',loc='left',fontsize=12,pad=12)
        ax.grid(axis='y',alpha=.22)
        ax.spines[['right','top']].set_visible(False)
        ax.legend(frameon=False,loc='upper right')
    axes[0].set_ylabel('Walks exceeding threshold (%)')
    fig.suptitle('Transfer 24    |    How often does the first search miss by more than this distance?',fontsize=14,fontweight='bold')
    fig.tight_layout(pad=1.4)
    fig.savefig(dst/'error_curves.png',dpi=155)

if __name__=='__main__':draw()

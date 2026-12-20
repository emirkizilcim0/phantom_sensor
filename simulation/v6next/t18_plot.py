"""Recreate report chart from saved per-walk outcomes only."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'slam_out/v6_next/transfer_18'
DOC=ROOT/'docs/reports/transfer_18_2026-12-18'
def main():
    DOC.mkdir(exist_ok=True,parents=True)
    report=json.loads((DATA/'test_report.json').read_text())
    a=np.load(DATA/'test_predictions.npz')
    xy=np.stack(np.meshgrid(*[(np.arange(24)-11.5)*.6]*2),-1).reshape(-1,2)
    y=a['target']
    p=xy[a['T14_ids'][:,0]]
    bearing=np.rad2deg(np.abs(np.angle(np.exp(1j*(np.arctan2(p[:,1],p[:,0])-np.arctan2(y[:,1],y[:,0]))))))
    radial=abs(np.linalg.norm(y,axis=1)-np.linalg.norm(p,axis=1))
    large=a['T14_dist'][:,0]>6
    ink='#173249';teal='#047963';orange='#bb4c21'
    plt.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12,5.8))
    fig.subplots_adjust(left=.08,bottom=.24,right=.965,top=.73,wspace=.29)
    fig.text(.043,.91,'Does the next search region help?',weight='bold',size=19)
    fig.text(.043,.85,'TRANSFER 18    /    384 hidden walks    /    48 unseen simulated buildings    /    Three listens per walk')
    for panel in (ax,bx):
        panel.set_axisbelow(True)
        panel.grid(axis='y',color='#dce5ee')
        panel.tick_params(length=0,pad=6)
    ax.set_title('Cumulative hits within 2 m',loc='left',weight='bold')
    x=np.arange(3)
    for name,color,offset in [('T14','#7b93aa',-.18),('T18',teal,.18)]:
        hits=np.array(report['scores'][name]['cumulative'])
        bars=ax.bar(x+offset,hits/len(y),.34,label=name,color=color)
        ax.bar_label(bars,labels=[f'{i/len(y):.1%}' for i in hits],padding=3,fontsize=9)
    ax.set(xticks=x,xticklabels=['First','First two','All three'],ylim=(0,1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False,loc='upper left',ncol=2)
    bx.set_title('First-choice error by walk',loc='left',weight='bold')
    for sel,color,name in [(~large,'#88a3ba','Up to 6 m'),(large,orange,'Over 6 m')]:
        bx.scatter(bearing[sel],radial[sel],s=16,color=color,alpha=.78,label=name,edgecolors='none')
    bx.axvline(90,color=ink,ls=':',lw=1)
    bx.set(xlim=(-3,183),xticks=[0,45,90,135,180],ylim=(-.1,max(6.5,radial.max()+1)),
           xlabel='Absolute bearing error (degrees)',ylabel='Absolute range error (m)')
    bx.legend(frameon=False,ncol=2,loc='upper right')
    fig.text(.043,.088,'T18 retains the first T14 recommendation. Each later region earns a hit only if all previous regions missed.',fontsize=9)
    fig.text(.043,.045,'Each point represents a walk. Color shows total position error. A small range error can coexist with a large bearing error.',fontsize=9)
    fig.savefig(DOC/'search.png',dpi=120)
    plt.close(fig)
if __name__=='__main__':main()

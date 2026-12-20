"""Capstone plots from the saved locked evaluation, no model selection."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'slam_out/v6_next/transfer_17'
DOC=ROOT/'docs/reports/transfer_17_2026-12-18'
INK='#162f45'
TEAL='#007866'
colors={'T12':'#8897a7','T14':'#c85b27','T15':'#905ea7','T16':'#357dc3','T17':TEAL}
def plot():
    DOC.mkdir(exist_ok=True,parents=True)
    a=np.load(DATA/'test_predictions.npz')
    r=json.loads((DATA/'test_report.json').read_text())
    plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','text.color':INK,
        'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'axes.spines.top':False,
        'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12,5.7),gridspec_kw={'width_ratios':[1.4,1]})
    fig.subplots_adjust(left=.075,right=.966,bottom=.23,top=.73,wspace=.27)
    fig.text(.044,.91,'Hidden walker localization',fontsize=20,weight='bold')
    fig.text(.045,.85,'TRANSFER 17    /    40 unseen simulated buildings    /    320 walks    /    One receiver',fontsize=10)
    for panel in (ax,bx):
        panel.set_axisbelow(True)
        panel.grid(axis='y',color='#dde5ec')
        panel.yaxis.set_major_formatter(PercentFormatter(1))
        panel.tick_params(length=0,pad=7)
    ax.set_title('First recommendation',loc='left',weight='bold',pad=12)
    ax.axvspan(6,12,color='#fdf2ea')
    for key,color in colors.items():
        d=np.sort(a[key+'_d'][:,0])
        ax.step(np.r_[0,d,14],np.r_[0,np.arange(1,len(d)+1)/len(d),1],where='post',
                label=key,c=color,lw=2.6 if key=='T17' else 1.5)
    ax.set(xlim=(0,12),ylim=(0,1.02),xlabel='Distance to person (m)',ylabel='Fraction within distance')
    ax.legend(ncol=5,loc='lower right',frameon=False,columnspacing=.7,handlelength=1.3,fontsize=9)
    ax.text(6.25,.17,'Large misses > 6 m',fontsize=9,color='#8d4726')
    bx.set_title('Three search regions',loc='left',weight='bold',pad=12)
    x=np.arange(len(colors))
    for offset,k,c,label in [(-.18,'any3','#9cb2c5','Any center'),(.18,'clear_hit',TEAL,'Clear center')]:
        y=[r['scores'][m][k] for m in colors]
        bars=bx.bar(x+offset,y,.34,color=c,label=label)
        bx.bar_label(bars,labels=[f'{v:.0%}' for v in y],padding=3,fontsize=8)
    bx.set(xticks=x,xticklabels=list(colors),ylim=(0,1),ylabel='Fraction within 2 m')
    bx.legend(loc='upper center',ncol=2,frameon=False,fontsize=9)
    fig.text(.045,.088,'Scored at decision time. T16 waits four extra seconds on flagged walks. All other models use three listens.',fontsize=9)
    fig.text(.045,.045,'Clear centers have more than 30 cm of obstacle clearance. The simulation assumes one hidden walker is present.',fontsize=9)
    fig.savefig(DOC/'localization.png',dpi=125)
    plt.close(fig)
if __name__=='__main__':plot()

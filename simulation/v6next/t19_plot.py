"""Generate the capstone comparison from saved test records."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'slam_out/v6_next/transfer_19'
DOC=ROOT/'docs/reports/transfer_19_2026-12-18'
def main():
    DOC.mkdir(exist_ok=True,parents=True)
    report=json.loads((OUT/'test_report.json').read_text())
    stats=report['scores']
    raw=np.load(OUT/'test_predictions.npz')
    ink='#16304a';orange='#ac4619';teal='#007768';gray='#7f97ad'
    plt.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,
        'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12,5.7))
    fig.subplots_adjust(left=.075,right=.96,bottom=.235,top=.73,wspace=.27)
    fig.text(.045,.91,'Hidden walker localization and direction',fontsize=19,weight='bold')
    fig.text(.045,.85,'TRANSFER 19    /    48 unseen simulated buildings    /    384 walks    /    One moving receiver')
    for panel in (ax,bx):
        panel.grid(axis='y',color='#dce5ee')
        panel.set_axisbelow(True)
        panel.tick_params(length=0,pad=6)
        panel.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title('Bearing estimates within 45°',loc='left',weight='bold')
    keys=['shuffled_axis','T14','T19','T19_axis']
    bars=ax.bar(np.arange(4),[stats[k]['within45'] for k in keys],width=.68,color=[gray,orange,teal,'#334e89'])
    ax.bar_label(bars,labels=[f"{stats[k]['within45']:.1%}" for k in keys],padding=4)
    ax.set(xticks=np.arange(4),xticklabels=['Swapped\nWi-Fi¹','T14\nposition','T19\nposition','T19\ndirection¹'],ylim=(0,1))
    bx.set_title('First recommendation',loc='left',weight='bold')
    bx.axvspan(6,13,color='#fcf0e6')
    for k,c in [('T14map',gray),('T14',orange),('T19',teal)]:
        x=np.sort(raw[k+'_dist'][:,0])
        bx.step(np.r_[0,x,14],np.r_[0,np.arange(1,len(x)+1)/len(x),1],where='post',lw=2.2,
                color=c,label=('Map only' if k=='T14map' else k))
    bx.set(xlim=(0,12),ylim=(0,1.02),xlabel='Distance to person (m)',ylabel='Fraction within distance')
    bx.legend(frameon=False,loc='lower right')
    fig.text(.046,.085,'¹ Standalone direction model, with the correct radio input or another walk from the same building.',fontsize=9)
    fig.text(.046,.044,'Position bars use the bearing of the first search center. Shading marks localization errors above 6 m.',fontsize=9)
    fig.savefig(DOC/'direction.png',dpi=120)
    plt.close(fig)
if __name__=='__main__':main()

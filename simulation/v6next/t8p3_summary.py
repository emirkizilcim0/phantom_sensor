"""Recompute descriptive diagnostics and figures from the frozen Phase 3 runs, without training."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

ROOT=Path(__file__).resolve().parents[2]
D=ROOT/'slam_out/v6_next/transfer_08_phase3'
DOC=ROOT/'docs/reports/t8_phase3_2026-12-17'
TEAL='#007f77'
NAVY='#21314a'
ORANGE='#c95b27'
GREY='#66788b'

def read(name):
    return json.loads((D/(name+'.json')).read_text())

def write(name, data):
    (DOC/name).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')

def save(fig, name):
    fig.savefig(DOC/(name+'.png'),dpi=155,bbox_inches='tight',facecolor='white')
    plt.close(fig)

def style(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['bottom','left']].set_color('#c9d2db')
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#ecf0f4')
    ax.tick_params(length=0,pad=6)

def region_scores(set_name,key):
    with np.load(D/f'resume_{set_name}_{key}.npz') as z:
        return dict(z)

def diagnostics():
    table=read('htx_aux')
    assert 'primary_passed' in table
    records=[]
    detail={}
    curves={}
    with np.load(D/'replicated_H.npz') as z:
        tx=z['tx']
        xy=z['xy']
        names=z['rooms']
        folds=z['folds']
        valid=z['valid']
        near=z['y'].astype(bool)
        pred=z['pred']
    assert len(names)==163 and len(set(names))==16
    for group in ('t4_3','dense'):
        item={}
        hit_sets={}
        for key in ('none_full','near_full','bins_full','reg_full','none_shuffled_csi','near_shuffled_csi',
                    'bins_shuffled_csi','reg_shuffled_csi','none_map_only','bins_no_person','prior_order'):
            z=region_scores(group,'bins_full' if key=='prior_order' else key)
            assert np.array_equal(z['rooms'],names) and np.allclose(z['y'],xy)
            cand=z['cand']
            dist=np.linalg.norm(cand-xy[:,None],axis=2)
            eligible=(dist<2).any(1)
            scores=z['prior'] if key=='prior_order' else z['scores'][:,:-1]
            ix=np.argmax(scores,axis=1)
            e=dist[np.arange(len(ix)),ix]
            hit=e<2
            hit_sets[key]=hit.astype(float)
            none=(z['scores'].argmax(1)==cand.shape[1]) if key!='prior_order' else np.zeros(len(hit),bool)
            side=xy[:,1]>0
            balanced=float((hit[side].mean()+hit[~side].mean())/2)
            reference=table[group][key] if key=='prior_order' else table[group][key]['first']
            assert abs(balanced-reference)<1e-6
            if key=='bins_full':
                for u in np.unique(names):
                    mask=names==u
                    records.append(dict(building=u,fold=int(folds[mask][0]),candidates=group,n=int(mask.sum()),
                                        eligible=int(eligible[mask].sum()),hits=int(hit[mask].sum()),
                                        median_m=round(float(np.median(e[mask])),3),none=int(none[mask].sum())))
                if group=='t4_3':
                    classes=(np.linalg.norm(cand-tx[:,None],axis=2)<3.5)
                    single_class=np.all(classes==classes[:,0,None],axis=1)
                    detail['candidate_diagnostics']=dict(
                        covered=int(eligible.sum()),uncovered=int((~eligible).sum()),
                        same_near_far_class_all_three=int(single_class.sum()),
                        near_far_mixed_and_covered=int((~single_class&eligible).sum()),
                        covered_and_none=int((eligible&none).sum()),
                        near_valid=int((valid&near).sum()),far_valid=int((valid&~near).sum()),
                        near_covered=int((valid&near&eligible).sum()),far_covered=int((valid&~near&eligible).sum()),
                        near_hits=int((valid&near&hit).sum()),far_hits=int((valid&~near&hit).sum()))
            curves[group,key]=e
            item[key]=dict(first_balanced=balanced,hits=int(hit.sum()),within_1m=int((e<1).sum()),
                           median_m=float(np.median(e)),p90_m=float(np.percentile(e,90)),
                           none_count=int(none.sum()) if key!='prior_order' else None,
                           hits_if_abstentions_count_as_misses=int((hit&~none).sum()))
        # Exploratory paired comparisons with identical building draws across models.
        groups,inv=np.unique(names,return_inverse=True)
        rng=np.random.default_rng(745)
        draws=rng.multinomial(len(groups),np.ones(len(groups))/len(groups),size=5000)
        weights=draws[:,inv]
        weights=.5*(weights*side/(weights@side)[:,None]+weights*(~side)/(weights@(~side))[:,None])
        extra={}
        for label in ('near_full','bins_full','reg_full'):
            for control in ('prior_order','none_map_only',label.replace('full','shuffled_csi')):
                diff=hit_sets[label]-hit_sets[control]
                gain=item[label]['first_balanced']-item[control]['first_balanced']
                extra[label+' vs '+control]=dict(gain=gain,interval=np.percentile(weights@diff,[2.5,97.5]).tolist(),
                                               wins=int(sum(diff>0)),losses=int(sum(diff<0)))
        item['exploratory']=extra
        detail[group]=item
    with (DOC/'building_results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    write('diagnostics.json',detail)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained',sharey=True)
    for ax,key,label in zip(axes,['t4_3','dense'],['Three search regions','Dense grid · 576 cells']):
        style(ax)
        for k,colour,desc in [('prior_order',GREY,'Original order'),('none_map_only',NAVY,'Map-only network'),
                             ('bins_shuffled_csi',ORANGE,'Shuffled Wi-Fi (bins)'),('bins_full',TEAL,'Wi-Fi + distance bins'),
                             ('near_full','#8b50a9','Wi-Fi + near/far')]:
            v=np.sort(curves[key,k])
            ax.step(np.r_[0,v],np.linspace(0,1,len(v)+1),where='post',color=colour,label=desc,lw=2.1)
        ax.axvline(2,c='#9daeba',ls='--')
        ax.set(xlim=(0,14),ylim=(0,1.01),xlabel='Error in metres',title=label)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_ylabel('Share of walks within distance')
    axes[1].legend(loc='lower right',fontsize=9,frameon=False)
    fig.suptitle('First-choice localization error  /  163 development walks',fontweight='bold',color=NAVY)
    save(fig,'fig6_error')
    z=region_scores('dense','bins_full')
    fig,axs=plt.subplots(1,3,figsize=(12,4.6),layout='constrained')
    for ax,u in zip(axs,np.unique(names)[:3]):
        i=np.flatnonzero(names==u)[0]
        cells=z['cand'][i]
        score=z['scores'][i,:-1]
        p=np.exp(score-score.max())
        p/=p.sum()
        grid=np.linspace(-6.9,6.9,24)
        assert np.allclose(cells,np.stack(np.meshgrid(grid,grid),axis=-1).reshape(-1,2))
        ax.imshow(p.reshape(24,24),origin='lower',extent=(-7.2,7.2,-7.2,7.2),
                  cmap='viridis',vmin=0,interpolation='nearest')
        ax.scatter(*cells[p.argmax()],marker='o',s=92,edgecolors='white',facecolors='none',lw=1.8,label='First cell')
        ax.scatter(*xy[i],marker='*',s=156,color='#f05437',edgecolor='white',label='Person')
        ax.scatter(0,0,marker='^',s=53,color='white',label='Robot')
        ax.scatter(*tx[i],marker='s',s=45,color='#ffa50a',label='Transmitter')
        ax.set(aspect='equal',xlim=(-7.3,7.3),ylim=(-7.3,7.3),title=f'{u}   /   {curves["dense","bins_full"][i]:.1f} m error',xlabel='x (m)')
        ax.set_facecolor('#331654')
    axs[0].set_ylabel('y (m)')
    axs[1].legend(ncol=4,loc='upper center',bbox_to_anchor=(.5,-.19),frameon=True,facecolor='#dfe5ec')
    fig.suptitle('Five-bin model · first walk in each of the first three buildings\nConditional cell scores, colour scaled separately per example',color=NAVY)
    save(fig,'fig7_heatmaps')
    return detail

def directional():
    audit=read('near_audit')
    results=read('htx_verify')
    assert 'holm' in results
    data=[('H_near_tx','Near transmitter'),('G_near_robot','Near robot'),
          ('B_left_of_heading','Left of heading'),('C_ahead','Ahead of robot')]
    fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
    ax=axes[0]
    style(ax)
    for i,(key,label) in enumerate(data):
        r=results[key]
        lo,hi=r['gain_ci']
        ax.plot([lo,hi],[i,i],lw=2,color=GREY)
        ax.scatter(r['gain'],i,color=TEAL if key=='H_near_tx' else NAVY,s=60,zorder=3)
        ax.annotate(f"{100*r['gain']:+.1f} pp",(r['gain'],i),xytext=(0,9),textcoords='offset points',ha='center',fontsize=9)
    ax.set(yticks=np.arange(4),yticklabels=[v[1] for v in data],ylim=(3.6,-.6),title='Gain over strongest control',xlabel='95% building bootstrap interval')
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.axvline(0,color=GREY,lw=1,ls='--')
    ax=axes[1]
    style(ax)
    rr=[(r[-3:],v['balanced']) for r,v in audit['by_building'].items() if v['balanced'] is not None]
    ax.barh(np.arange(len(rr)),[r[1] for r in rr],color=TEAL)
    ax.set(yticks=np.arange(len(rr)),yticklabels=[x[0] for x in rr],xlim=(0,1),title='Near/far accuracy by building',xlabel='Balanced accuracy · both classes available')
    ax.axvline(.5,color=NAVY,lw=1,ls='--')
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    fig.suptitle('Four-second walking observations  /  development data',fontweight='bold',color=NAVY)
    save(fig,'fig4_controls')

if __name__=='__main__':
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.titleweight':'bold','axes.titlepad':12})
    if (D/'near_audit.json').exists() and 'holm' in read('htx_verify'):
        directional()
    if 'primary_passed' in read('htx_aux'):
        print(diagnostics()['candidate_diagnostics'])

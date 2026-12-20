"""Build Transfer 12 figures, cross-check results and archive reproducibility files."""
from pathlib import Path
import numpy as np
import torch
import shutil,csv,zipfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from t12_eval import OUT,XY,w,N,t,ts

DOC=Path(__file__).resolve().parents[2]/'docs/reports/t12_2026-12-18'
def main():
    assert w.read(OUT/'lock.json')==t.hashes()
    DOC.mkdir(exist_ok=True,parents=True)
    for name in ['PLAN.md','train.json','val.json','test.json','audit_train.json','audit_val.json','audit_test.json','val_results.json','test_results.json','test_predictions.npz','lock.json']:
        shutil.copyfile(OUT/name,DOC/name)
    with zipfile.ZipFile(DOC/'weights.zip','w',zipfile.ZIP_DEFLATED) as zf:
        for file in (OUT/'models.pt',ts.HOME/'decode.pt',ts.HOME/'encoder.pt',OUT/'lock.json'):
            zf.write(file,str(file.relative_to(DOC.parents[2])))
    a=np.load(OUT/'test_predictions.npz')
    rooms=w.read(OUT/'test.json')
    r=w.read(OUT/'test_results.json')
    y=a['y']
    side=y[:,1]>0
    methods=['scan','last_t10','last','stationary','two','mobile']
    labels=['Scan only','T10 final stop','T12 final stop','Stay for three','Move · last two','Move · all three']
    entries=[];all_hits={}
    for method in methods:
        indices=a[method]
        assert (np.diff(np.sort(indices,1),axis=1)>0).all()
        e=np.linalg.norm(XY[indices]-y[:,None],axis=-1)
        hit=e[:,0]<2
        all_hits[method]=hit
        for k,good in [('first',hit),('coverage',e.min(1)<2)]:
            assert np.isclose(r['results'][method][k],.5*(good[side].mean()+good[~side].mean()))
        assert np.isclose(r['results'][method]['median'],np.median(e[:,0]))
        for i,row in enumerate(rooms):
            sub=e[i*N:(i+1)*N]
            entries.append(dict(building=row['name'],model=method,walks=N,first=int((sub[:,0]<2).sum()),
                                any_hit=int((sub.min(1)<2).sum()),median=float(np.median(sub[:,0]))))
    with (DOC/'buildings.csv').open('w',newline='') as fh:
        wr=csv.DictWriter(fh,fieldnames=entries[0]);wr.writeheader();wr.writerows(entries)
    for ref in ['last_t10','last','stationary']:
        m=all_hits['mobile'];p=all_hits[ref]
        print(ref,'wins losses',int((m&~p).sum()),int((p&~m).sum()))
    fig,axes=plt.subplots(1,2,figsize=(11.8,4.6),layout='constrained')
    colors=['#97a4b3','#445264','#536f97','#ac643b','#328594','#006861']
    for ax,k,title in zip(axes,['first','coverage'],['First choice within 2 m','Any of three within 2 m']):
        values=[r['results'][key][k] for key in methods]
        bars=ax.barh(labels,values,color=colors,height=.63)
        ax.bar_label(bars,labels=[f'{v:.1%}' for v in values],padding=4)
        ax.set(xlim=(0,max(values)*1.25))
        ax.invert_yaxis();ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set_title(title,fontweight='bold',pad=14)
        ax.set_axisbelow(True);ax.grid(axis='x',color='#e9edf0')
        ax.tick_params(length=0,pad=6)
        for spine in ax.spines.values():spine.set_visible(False)
    fig.suptitle('Hidden walkers   /   24 new simulated buildings   /   192 paired walks',fontweight='bold',color='#193857')
    fig.supxlabel('Each listen lasts 4 seconds. All methods use the same final target and receiver position.',fontsize=10)
    fig.savefig(DOC/'results.png',dpi=145)
    print('verified lock, first hit, coverage, median and distinct picks')
if __name__=='__main__':main()

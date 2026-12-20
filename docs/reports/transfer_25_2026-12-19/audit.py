"""Independent readback using only saved decisions, geometry and reported metrics."""
from pathlib import Path
import hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'slam_out/v6_next/transfer_25'
BASE=Path('D:/kiroshi_cache/v6_next/transfer_25')
def load(p):return json.loads(p.read_text())
def audit():
    lock=load(OUT/'lock.json')
    for name,h in lock.items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h
    seen=set()
    keys=('seed','digest','window_hash')
    for path in OUT.parent.glob('transfer_*/*.json'):
        if path.parent==OUT:continue
        if path.stem not in ('train','val','test','matched','dev','map'):continue
        rows=load(path)
        if isinstance(rows,list):
            for r in rows:
                if isinstance(r,dict):seen.update(r.get(k) for k in keys)
    g=(np.arange(24)-11.5)*.6
    xy=np.stack(np.meshgrid(g,g),-1).reshape(-1,2)
    summary={}
    for part in ('test','matched'):
        rows=load(OUT/(part+'.json'))
        p=np.load(OUT/(part+'_predictions.npz'))
        report=load(OUT/(part+'_report.json'))
        y=p['target']
        assert len(rows)*8==len(y)
        for j,r in enumerate(rows):
            assert not seen.intersection(r[k] for k in keys)
            seen.update(r[k] for k in keys)
            with np.load(BASE/(r['name']+'_trip.npz')) as trip:
                assert np.allclose(y[8*j:8*j+8],trip['paths'][:,-1]-trip['poses'][2],atol=1e-5)
            with np.load(BASE/(r['name']+'_radio.npz')) as radio:
                assert np.array_equal(radio['last'],np.arange(8)*2025+np.array([[399],[1099],[2024]]))
        i=np.arange(len(y));donor=p['donor']
        assert (i!=donor).all() and (i//8==donor//8).all() and np.array_equal(np.sort(donor),i)
        def idset(k):return p['intact_'+k]
        assert np.array_equal(np.sort(idset('T24')),np.sort(idset('T25')))
        data={};masks={}
        for name in ('T24','T25'):
            pt=xy[idset(name)]
            d=np.linalg.norm(pt-y[:,None],axis=2)
            angle=np.sum(pt[:,0]*y,1)/(np.linalg.norm(pt[:,0],axis=1)*np.linalg.norm(y,axis=1))
            b=angle>=np.sqrt(.5)
            e=d[:,0]
            metrics={'bearing':b.mean(),'any3':(d.min(1)<2).mean(),'over6':(e>6).mean(),'first':(e<2).mean(),
                     'median':np.median(e),'p90':np.percentile(e,90)}
            for k,v in metrics.items():assert np.isclose(v,report['scores'][name][k])
            masks[name]=e>6
            data[name]=dict(large=int((e>6).sum()),angular_hits=int(b.sum()),hits=int((e<2).sum()))
        for name in ('base','tight','wide'):
            a,width,near,far=idset(name).T
            r=np.linalg.norm(y.astype(float),axis=1)
            align=(y[:,0]*np.cos(a)+y[:,1]*np.sin(a))/r
            direction=align>=np.cos(np.radians(width/2))
            distance=(r>=near)&(r<=far)
            hit=direction&distance
            masks[name]=hit
            assert np.isclose(hit.mean(),report['funnels'][name]['hit'])
            area=np.pi*width/360*(far**2-near**2)
            if name=='base':budget=area
            if name=='tight':assert (area<=budget+1e-6).all()
            data[name]=dict(inside=int(hit.sum()),outside_angle=int((~direction).sum()),
                            outside_range_only=int((direction&~distance).sum()),
                            full_circle=int((width>=360).sum()),
                            narrowest=float(width.min()),widest=float(width.max()))
        def transition(a,b):
            x,z=masks[a],masks[b]
            return [int((x&~z).sum()),int((~x&z).sum())]
        data['over6_fixed_new']=transition('T24','T25')
        data['funnel_lost_gained']=transition('base','tight')
        data['accepted']=int(p['intact_accept'].sum())
        summary[part]=data
    print(summary)
    (OUT/'checks.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':audit()

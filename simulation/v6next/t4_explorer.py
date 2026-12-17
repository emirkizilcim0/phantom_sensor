"""Offline held-out replay. Ground truth is available only in the visualization and evaluation."""
import json
import numpy as np
from t4_rooms import OUT,AREAS,read
from t3_explorer import PAGE

DOC=OUT.parents[2]/'docs/reports/v6_transfer_04_2026-12-16'

def pack():
    d=dict(np.load(OUT/'new.npz'))
    z=dict(np.load(OUT/'decisions.npz'))
    meta=read(OUT/'rooms.json')
    rooms=[]
    rows=d['rows']
    for j,name in enumerate(d['names']):
        r=meta[name]
        ix=np.where(rows[:,0]==j)[0]
        order=ix[np.lexsort((rows[ix,3],rows[ix,1]))]
        img=np.load(AREAS/f'maps_{name}.npz')['DIV5'][-1]
        pos=d['proposals'][j]+[2,0]
        record=dict(name=str(name),group=0,stops=[r['stops'][k] for k in r['routes']['DIV5']['stops']],
            tx=r['tx'],sites=r['positions'],layers=[np.flatnonzero(a).tolist() for a in img[:2]],
            points=pos.round(5).tolist(),old=(d['old'][j]+[2,0]).round(5).tolist(),
            flags=z['geometry'][j].astype(int).tolist(),picks={})
        for k in ('map','natural','old','pure','off','b3','hi','plant','example_shuffle'):
            record['picks'][k]=z['map' if k=='old' else k][order].reshape(r['n'],8).tolist()
        np.testing.assert_allclose(d['y'][order[::8]]+[2,0],r['positions'],atol=1e-5)
        rooms.append(record)
    return json.dumps(rooms,separators=(',',':'))

def write():
    DOC.mkdir(parents=True,exist_ok=True)
    s=PAGE.replace('TRANSFER 03','TRANSFER 04').replace('Where would the robot search?','Does Wi-Fi change the first guess?')
    def swap(start,end,content):
        nonlocal s
        a=s.index(start)
        b=s.index(end,a)
        s=s[:a]+content+s[b:]
    swap('<p>Explore','<main>','''<p>All 28 unseen buildings. The map model proposes three search areas. The Wi-Fi network chooses which to try first. Each trial has one person hidden from every scan.</p>
<div style="margin:10px 0"><button id="rescue">Wi-Fi helped</button> <button id="harm">Wi-Fi hurt</button> <button id="any">Choice changed</button> <span id="totals"></span></div>''')
    swap('<h2>What','<script>', '''<h2>Reading the replay</h2>
<p>Green marks the first choice. Blue circles are the two alternatives in the original map order. The numbers along the route mark listening stops. Each observation contains five 10-second windows. Choose a filter repeatedly to step through matching observations. Filters use the 2 m criterion and raw trial counts.</p>
<p>Floor and clearance checks use hidden simulator geometry after prediction. They describe the proposed centre only. The planted signal is an artificial positive control. The example shuffle uses a single permutation, while the report averages all within-group assignments.</p>''')
    swap('const names=','const item=',"""const names={natural:'04 · Map + Wi-Fi experiment',map:'04 · Map alone',old:'03 · Previous map model',pure:'04 · Wi-Fi score only',off:'04 · Body response removed',b3:'04 · Chest and abdomen',hi:'04 · Higher SNR',example_shuffle:'04 · Example shuffle',plant:'Control · Artificial cue'};
const choices={rescue:[],harm:[],any:[]};
function distance(a,b){return Math.hypot(a[0]-b[0],a[1]-b[1])}
data.forEach((r,j)=>r.sites.forEach((y,i)=>r.picks.natural[i].forEach((k,d)=>{
 if(!k)return;
 const a=distance(y,r.points[0])<2,b=distance(y,r.points[k])<2;
 choices.any.push([j,i,d]);
 if(a&&!b)choices.harm.push([j,i,d]);
 if(b&&!a)choices.rescue.push([j,i,d]);
})));
for(let tag in choices){
 const btn=el(tag),list=choices[tag];let num=0;
 btn.disabled=list.length===0;btn.textContent+=' ('+list.length+')';
 btn.onclick=()=>{const [j,i,d]=list[num++%list.length];el('room').value=j;load();el('site').value=i;el('draw').value=d;el('model').value='natural';el('truth').checked=true;render()}
}
""")
    s=s.replace(" in r.pred"," in r.picks").replace("old:'map'","old:'natural'").replace("(i<14?'Primary':'Replication')","'Building '+(i+1)")
    swap(' const y=r.sites','err=P.map',""" const id=r.picks[k][i][d],orig=k==='old'?r.old:r.points;
 const order=[id,...[0,1,2].filter(u=>u!==id)],P=order.map(u=>orig[u]),y=r.sites[i],""")
    swap(" el('note').textContent"," ctx.fillStyle='#12232f'", """ const validity=r.flags[k==='old'?0:1][id];
 const status=validity[2]?'Clear and hidden':validity[1]?'Clear but visible':validity[0]?'Too near an obstacle':'Outside usable floor';
 el('note').textContent=(k==='old'?'Previous search model. ':'Selected map candidate '+(id+1)+' of 3. ')+(show?'Simulator check · '+status+'.':'');
 """)
    s=s.replace('REPLAY_DATA',pack())
    (DOC/'replay.html').write_text(s,encoding='utf8')

if __name__=='__main__':write()

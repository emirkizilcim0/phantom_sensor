"""Generate a self-contained inspection page for every deployment-style map and held-out prediction."""
import json
import numpy as np
from t3_audit import OUT,read

DOC=OUT.parents[2]/'docs/reports/v6_transfer_03_2026-12-16'

def pack():
    z=np.load(OUT/'predictions.npz')
    w=np.load(OUT/'replication/predictions.npz')
    rooms=[]
    variants=['old_csi','old_nocsi','map','x','shuffled','off','b3']
    for j,(path,manifest) in enumerate([('buildings','new.json'),('replication','replication/manifest.json')]):
        for i,(name,r) in enumerate(read(OUT/manifest).items()):
            img=np.load(OUT/path/f'maps_{name}.npz')['DIV5'][-1]
            record=dict(name=name,group=j,stops=[r['stops'][k] for k in r['routes']['DIV5']['stops']],
                        tx=r['tx'],sites=r['positions'],layers=[np.flatnonzero(a).tolist() for a in img[:2]])
            if j==0:
                assert name==z['names'][i]
                rows=z['rows']
                indices=np.where(rows[:,0]==i)[0]
                order=indices[np.lexsort((rows[indices,3],rows[indices,1]))]
                record['pred']={k:(z[k][order].reshape(r['n'],8,3,2)+[2.,0.]).round(4).tolist() for k in variants}
            else:
                record['pred']={k:(w['p'][k0,w['room']==i][0]+[2.,0.]).round(4).tolist()
                                for k0,k in enumerate(['old_nocsi','map','risk'])}
            rooms.append(record)
    return json.dumps(rooms,separators=(',',':'))

PAGE="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>V6 | Hidden position replay</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1120px;padding:28px 4%;background:#f5f4ef;color:#142b35;font:16px/1.45 'Segoe UI',sans-serif}
h1{font-size:clamp(27px,4vw,43px);margin:6px 0;letter-spacing:-1.3px;line-height:1.12}
h2{font-size:17px;margin:5px 0}p{margin:9px 0 16px}small,label{color:#41616c;font-weight:600}
main{display:grid;grid-template-columns:minmax(320px,1.65fr) minmax(285px,1fr);gap:24px}canvas{width:100%;display:block;border-radius:12px}
aside{background:white;border:1px solid #dde1dc;border-radius:12px;padding:22px}
select{padding:8px 6px;width:100%;font:inherit;color:inherit;background:white;border:1px solid #abc2c6;border-radius:6px;margin:4px 0 11px}
input[type=range]{width:100%;accent-color:teal}b{font-weight:650}button{font:inherit;border:none;background:#174f59;color:white;border-radius:5px;padding:6px 12px;cursor:pointer}
.metrics{display:flex;gap:22px;justify-content:space-between;margin:14px 0;border-top:1px solid #ddd;padding-top:14px}.metrics b{display:block;font-size:25px}
#result{background:#e9f3ee;padding:11px;border-radius:6px;font-weight:600}.legend{font-size:14px;margin:10px 0}.legend span{white-space:nowrap;margin-right:14px}
@media(max-width:770px){main{display:flex;flex-direction:column}body{padding:17px}aside{order:-1}.metrics{margin:7px 0}}
</style>
<small>KIROSHI OPTICS &nbsp; / &nbsp; SIMULATED SEARCH &nbsp; / &nbsp; TRANSFER 03</small>
<h1>Where would the robot search?</h1>
<p>Explore 54 unseen buildings. Each mission has one hidden person. The robot receives only its own LiDAR observations, measured poses and, for selected models, Wi-Fi.</p>
<main><div><canvas id="scene" width="864" height="864" aria-label="Route, online map, prediction circles and optional true position"></canvas>
<div class="legend"><span>🟠 True position</span><span>🟢 First guess</span><span>🔵 Other guesses</span><span>＋ Transmitter</span></div>
<small>Grid spacing is 1 m. The robot travels from stop 1 to stop 5. White cells mark obstacles, blue-grey cells mark observed free space and dark cells are unknown.</small></div>
<aside><label>Building<select id="room"></select></label>
<label>Prediction source<select id="model"></select></label>
<label id="lab">Observation<select id="draw"></select></label>
<label for="site" id="siteText"></label><input type="range" id="site" min="0" value="0">
<div style="display:flex;gap:7px;margin:6px 0 13px"><button id="prev">Previous</button><button id="next">Next site</button></div>
<label><input id="truth" type="checkbox" checked> Reveal true position</label>
<div class="metrics"><div><small>First error</small><b id="one"></b></div><div><small>Closest of three</small><b id="three"></b></div></div>
<div id="result"></div><p id="note"></p>
<small>Each circle has a 2 m radius. Only the evaluator knows the closest guess. Circles show search coverage and can extend outside usable floor.</small></aside></main>
<h2>What changes as the person moves to another site?</h2>
<p>The map model produces the same guesses for every hidden position on a route. Compare its output with the fused model and the shuffled or removed-body controls. The additional 40 buildings have map results only.</p>
<script>
const data=REPLAY_DATA, el=k=>document.getElementById(k),ctx=el('scene').getContext('2d');
const names={map:'03 · Learned map search',x:'03 · Map + Wi-Fi',old_csi:'02 · Map + Wi-Fi',old_nocsi:'02 · Without Wi-Fi',risk:'03 · Cautious first guess',shuffled:'03 · Shuffled Wi-Fi',off:'03 · Body response removed',b3:'03 · Chest and abdomen'};
const item=(a,b)=>new Option(b,a);
data.forEach((r,i)=>el('room').add(item(i,(i<14?'Primary':'Replication')+' · '+r.name)));
['Breathing','Breathing + sway','Small lean','Motionless'].forEach((a,i)=>[1,2].forEach(n=>el('draw').add(item(2*i+n-1,a+' / '+n))));
function load(){
 const r=data[+el('room').value],old=el('model').value;
 el('model').innerHTML='';Object.keys(names).filter(k=>k in r.pred).forEach(k=>el('model').add(item(k,names[k])));
 el('model').value=(old in r.pred)?old:'map';el('site').max=r.sites.length-1;el('site').value=0;el('lab').hidden=!!r.group;render()
}
function render(){
 const r=data[+el('room').value],k=el('model').value,i=+el('site').value,d=+el('draw').value,show=el('truth').checked;
 const y=r.sites[i],P=r.group?r.pred[k]:r.pred[k][i][d],err=P.map(p=>Math.hypot(p[0]-y[0],p[1]-y[1])),e=Math.min(...err);
 el('siteText').textContent='Hidden site '+(i+1)+' of '+r.sites.length;
 el('one').textContent=show?err[0].toFixed(2)+' m':'—';el('three').textContent=show?e.toFixed(2)+' m':'—';
 el('result').textContent=!show?'True location hidden':err[0]<2?'First guess within 2 m':e<2?'Only a later guess is within 2 m':'All guesses miss by 2 m or more';
 el('note').textContent=r.group?'Additional map-only study. Same route and positions for each model.':'Five 10-second listens. Test observations vary body orientation and simulated noise.';
 ctx.fillStyle='#12232f';ctx.fillRect(0,0,864,864);
 for(let l of [1,0]){ctx.fillStyle=l?'#445c66':'#ebefe9';for(let j of r.layers[l])ctx.fillRect((j%96)*9,(95-Math.floor(j/96))*9,9,9)}
 const X=x=>60*(x+5.2),Y=y=>60*(7.2-y);
 function line(a,b,c,w){ctx.strokeStyle=c;ctx.lineWidth=w;ctx.beginPath();ctx.moveTo(X(a[0]),Y(a[1]));ctx.lineTo(X(b[0]),Y(b[1]));ctx.stroke()}
 for(let j=-7;j<10;j++){line([j,-8],[j,8],'#ffffff1c',1);line([-6,j],[10,j],'#ffffff1c',1)}
 function ball(p,rad,c,f,w=2){ctx.beginPath();ctx.arc(X(p[0]),Y(p[1]),rad,0,2*Math.PI);ctx.fillStyle=f;ctx.fill();ctx.strokeStyle=c;ctx.lineWidth=w;ctx.stroke()}
 function mark(p,s,c){ctx.font='bold 21px Segoe UI';ctx.fillStyle=c;ctx.textBaseline='middle';ctx.textAlign='center';ctx.fillText(s,X(p[0]),Y(p[1]))}
 for(let j of [2,1,0]){let c=j?'#84bdff':'#65efb6';ctx.setLineDash(j?[10,7]:[]);ball(P[j],120,c,c+'15',j?3:5);ctx.setLineDash([]);ball(P[j],18,'#12232f',c);mark(P[j],j+1,'#0a2234')}
 for(let j=1;j<5;j++)line(r.stops[j-1],r.stops[j],'#f4f6ef',4);
 r.stops.forEach((p,j)=>{ball(p,13,'#193443','#f4f6ef');mark(p,j+1,'#18323f')});
 ball(r.tx,14,'#fdd892','#12232f');mark(r.tx,'+','#fdd892');
 if(show){ball(y,15,'#fff5cd','#f08431',4);ball(y,4,'#12232f','#12232f')}
}
el('room').onchange=load;for(let k of ['model','draw','truth','site'])el(k).oninput=render;
for(let k of ['prev','next'])el(k).onclick=()=>{let t=el('site'),n=1+Number(t.max);t.value=(+t.value+(k=='prev'?-1:1)+n)%n;render()};
load()</script></html>"""

if __name__=='__main__':
    DOC.mkdir(parents=True,exist_ok=True)
    (DOC/'replay.html').write_text(PAGE.replace('REPLAY_DATA',pack()),encoding='utf-8')

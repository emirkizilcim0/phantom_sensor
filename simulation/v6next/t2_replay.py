"""transfer_02 offline replay (CPU, saved test predictions only). Trial selection is fixed BEFORE looking at errors:
for every test building and route, the first scheduled trial of each motion class. Output: a single HTML file.
    python simulation/v6next/t2_replay.py [ROUTE] -> docs/reports/v6_transfer02_2026-12-16/replay_<ROUTE>.html"""
import base64
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "slam_out/v6_next/transfer_02"
DOC = ROOT / "docs/reports/v6_transfer02_2026-12-16"
CACHE = Path("D:/kiroshi_cache/v6_next/transfer_02")
MODES = ("breathing", "breathing+sway", "shift/lean", "stationary")


def main():
    route = sys.argv[1] if len(sys.argv) > 1 else "DIV5"
    man = json.loads((OUT / "manifest.json").read_text())
    c = dict(np.load(OUT / "predictions" / f"{route}_csi.npz")); n = dict(np.load(OUT / "predictions" / f"{route}_nocsi.npz"))
    rows, rooms = c["rows"], c["rooms"]
    trials, seen = [], set()
    for i, r in enumerate(rows):
        key = (int(r[0]), int(r[3]))
        if key in seen:
            continue
        seen.add(key)
        rn = str(rooms[int(r[0])]); R = man["rooms"][rn]
        maps = np.load(CACHE / f"maps_{rn}.npz")[route][-1]                      # causal map after the last stop
        img = np.where(maps[0], 0, np.where(maps[1], 2, 1)).astype(np.uint8)       # 0 occupied, 1 unknown, 2 free
        heat = c["csi/heat"][i].astype(np.float32); heat = (255 * heat / heat.max()).astype(np.uint8)
        sh = np.array([2.0, 0.0])
        hyp = lambda d, k: [dict(x=float(d[f"{k}/hyp_xy"][i, j, 0] + 2), y=float(d[f"{k}/hyp_xy"][i, j, 1]),
                                 p=float(np.exp(d[f"{k}/hyp_logit"][i, j]) / np.exp(d[f"{k}/hyp_logit"][i]).sum()))
                            for j in np.argsort(-d[f"{k}/hyp_logit"][i])]
        pref = [[float(c[f"csi_prefix{p}/top1"][i, 0] + 2), float(c[f"csi_prefix{p}/top1"][i, 1])]
                for p in range(1, 6) if f"csi_prefix{p}/top1" in c]
        t = c["target"][i] + sh
        best = hyp(c, "csi")[0]
        trials.append(dict(room=rn, motion=MODES[int(r[3])], map=base64.b64encode(img.tobytes()).decode(), heat=base64.b64encode(heat.tobytes()).decode(),
                           stops=[R["stops"][s] for s in R["routes"][route]["stops"]], tx=R["tx"], truth=[float(t[0]), float(t[1])],
                           csi=hyp(c, "csi"), nocsi=hyp(n, "nocsi"), prefix=pref,
                           err=float(np.hypot(best["x"] - t[0], best["y"] - t[1]))))
    html = HTML.replace("__DATA__", json.dumps(trials)).replace("__ROUTE__", route)
    DOC.mkdir(parents=True, exist_ok=True)
    (DOC / f"replay_{route}.html").write_text(html, encoding="utf-8")
    print("trials", len(trials))


HTML = r"""<!doctype html><meta charset="utf-8"><title>transfer_02 replay __ROUTE__</title>
<style>body{font:14px system-ui;margin:16px;background:#fafafa}canvas{border:1px solid #ccc;background:#fff}
#info{white-space:pre;font-family:monospace}label{margin-right:12px}</style>
<h3>transfer_02 replay — route __ROUTE__ (test buildings, saved predictions; trials fixed by rule, not by error)</h3>
<div><button id=prev>&lt;</button> <span id=idx></span> <button id=next>&gt;</button>
<label><input type=checkbox id=heat checked> CSI heatmap</label><label><input type=checkbox id=noc checked> no-CSI model</label>
<label>stops shown <input type=range id=pre min=1 max=5 value=5></label></div>
<canvas id=c width=640 height=640></canvas><div id=info></div>
<script>
const T=__DATA__,G=96,X0=-5.2,Y0=-7.2,CELL=0.15,S=640/14.4;let k=0;
const px=(x,y)=>[(x-X0)*S,640-(y-Y0)*S];
function dec(b){const s=atob(b),a=new Uint8Array(s.length);for(let i=0;i<s.length;i++)a[i]=s.charCodeAt(i);return a}
function draw(){const t=T[k],c=document.getElementById('c').getContext('2d');c.clearRect(0,0,640,640);
 const m=dec(t.map),col=[[60,60,60],[205,205,205],[255,255,255]],im=c.createImageData(96,96);
 for(let r=0;r<96;r++)for(let q=0;q<96;q++){const v=m[r*96+q],o=((95-r)*96+q)*4;im.data.set([...col[v],255],o)}
 const off=document.createElement('canvas');off.width=96;off.height=96;off.getContext('2d').putImageData(im,0,0);
 c.imageSmoothingEnabled=false;c.drawImage(off,0,0,640,640);
 if(document.getElementById('heat').checked){const h=dec(t.heat);for(let r=0;r<48;r++)for(let q=0;q<48;q++){const v=h[r*48+q];if(v<8)continue;
  c.fillStyle=`rgba(220,30,30,${v/255*0.6})`;const [a,b]=px(-7.2+2+q*0.3,-7.2+(r+1)*0.3);c.fillRect(a,b,0.3*S,0.3*S)}}
 const n=+document.getElementById('pre').value;c.strokeStyle='#1565c0';c.lineWidth=2;c.beginPath();
 t.stops.forEach((s,i)=>{const [a,b]=px(...s);i?c.lineTo(a,b):c.moveTo(a,b)});c.stroke();
 t.stops.forEach((s,i)=>{const [a,b]=px(...s);c.fillStyle=i<n?'#1565c0':'#90caf9';c.beginPath();c.arc(a,b,6,0,7);c.fill();c.fillText(i+1,a+8,b-8)});
 let [a,b]=px(...t.tx);c.fillStyle='#2e7d32';c.fillRect(a-6,b-6,12,12);c.fillText('Tx',a+8,b);
 [a,b]=px(...t.truth);c.strokeStyle='#000';c.lineWidth=3;c.beginPath();c.moveTo(a-8,b-8);c.lineTo(a+8,b+8);c.moveTo(a+8,b-8);c.lineTo(a-8,b+8);c.stroke();
 const P=t.prefix[Math.min(n,t.prefix.length)-1];
 t.csi.forEach((h,i)=>{const [a,b]=px(h.x,h.y);c.fillStyle=['#d81b60','#f06292','#f8bbd0'][i];c.beginPath();c.arc(a,b,9-2*i,0,7);c.fill();c.fillStyle='#000';c.fillText('W'+(i+1),a+10,b+4)});
 if(document.getElementById('noc').checked)t.nocsi.forEach((h,i)=>{const [a,b]=px(h.x,h.y);c.strokeStyle='#6a1b9a';c.lineWidth=2;c.strokeRect(a-6+i,b-6+i,12-2*i,12-2*i)});
 if(P){[a,b]=px(...P);c.strokeStyle='#ff6f00';c.lineWidth=2;c.beginPath();c.arc(a,b,12,0,7);c.stroke()}
 document.getElementById('idx').textContent=`${k+1} / ${T.length}`;
 document.getElementById('info').textContent=`building ${t.room}   motion ${t.motion}   Top-1 (Wi-Fi model) error ${t.err.toFixed(2)} m\n`+
  `Wi-Fi model hypotheses (pink, W1..W3): `+t.csi.map(h=>`(${h.x.toFixed(1)}, ${h.y.toFixed(1)}) p=${h.p.toFixed(2)}`).join('  ')+
  `\nNo-Wi-Fi model (purple squares): `+t.nocsi.map(h=>`(${h.x.toFixed(1)}, ${h.y.toFixed(1)}) p=${h.p.toFixed(2)}`).join('  ')+
  `\nOrange ring: Wi-Fi Top-1 after ${Math.min(n,t.prefix.length)} stop(s). Black cross: ground truth (evaluation overlay only).\nMap: dark occupied, grey unknown, white free (causal LiDAR after the last stop).`}
['prev','next'].forEach((id,d)=>document.getElementById(id).onclick=()=>{k=(k+(d?1:T.length-1))%T.length;draw()});
['heat','noc','pre'].forEach(id=>document.getElementById(id).oninput=draw);draw();
</script>"""

if __name__ == "__main__":
    main()

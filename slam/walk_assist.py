"""Optional simulator-only assistance for a stationary robot. No truth, navigation grid or scene inputs."""
from collections import deque
import json
import sys
import numpy as np
import torch
from models import walk_sensing as ws

class WalkAssist:
    def __init__(self,tx):
        self.tx=np.asarray(tx,float)[:2].copy()
        w=torch.load(ws.HOME/'listen.pt',map_location='cpu',weights_only=True)
        self.policy=json.loads((ws.HOME/'policy.json').read_text())['search']
        self.alpha=w['alpha']
        self.head=w['head']
        self.threshold=w['threshold']
        self.assist=w['assist']
        self.net=ws.load_search()
        guard=torch.load(ws.HOME/'interference.pt',map_location='cpu',weights_only=True)
        self.guard=ws.load_heads(guard['models'])
        self.guard_threshold=guard['threshold']
        self.wifi=ws.load_heads(w['wifi'])
        self.fusion=ws.load_heads(w['fusion'])
        self.rank=ws.load_heads(w['rank']) if w['rerank'] and self.policy=='T6' else None
        if self.policy in ('T3','T4'):
            root=ws.HOME.parents[2]
            for d in ('simulation','simulation/robot_testing','simulation/v6next'):
                if str(root/d) not in sys.path:sys.path.insert(0,str(root/d))
            from t4_floor import Screen
            self.screen=Screen()
        self.last_seen=-np.inf
        self.previous_visible=False
        self.reset()

    def reset(self):
        self.history=deque(maxlen=9)
        self.current=None
        self.interference=None
        self.pending=False

    def segment(self,data):
        # One descriptor per half-second. History never spans two different stops.
        if len(data)>=400:
            self.history.append(ws.describe(data[None,-400:])[0])
            self.interference=float(ws.score(self.guard,ws.spectrum(data[None,-400:]))[0])
            self.pending=True

    def infer(self,dists,heading,robot,base):
        """The exact same window and scan representations used in the replay benchmark."""
        if not self.history:return None
        x=ws.context(np.stack(self.history))[-1:]
        wifi=float(ws.score(self.wifi,x)[0])
        fused=float(ws.score(self.fusion,ws.fusion_features(x,base[None]))[0])
        value=wifi if self.head=='wifi' else fused
        m=ws.scan_map(dists,heading)[None]
        heat,reg=ws.spatial(self.net,m)
        if self.policy=='T6':
            p,s=ws.proposals(reg,self.alpha)
            if self.rank:
                z=ws.score(self.rank,ws.ranking_features(x,p,(self.tx-robot)[None],s))
                p=p[:,np.argsort(-z[0])]
        else:
            b,g=self.screen.encode(torch.tensor(m))
            p=self.screen.candidates(b,g,.45 if self.policy=='T4' else 0.)[0].numpy()
        # The heatmap is learned on hidden targets. The sector is only an uncertainty display.
        blocked=self.interference>=self.guard_threshold
        return dict(wifi=wifi,fusion=fused,head=self.head,threshold=self.threshold,blocked=blocked,
                    alert=self.assist and not blocked and value>=self.threshold,
                    regions=robot+p[0],heat=heat[0],origin=robot.copy(),policy=self.policy,
                    ranked=self.rank is not None)

    def update(self,t,dists,heading,robot,fusion,report):
        people=report['people']
        visible=any(q['status']=='LoS' for q in people)
        # Do not seed ten seconds of memory from a single startup scan.
        confirmed=visible and report['count_visible']>0
        if confirmed and self.previous_visible:
            self.last_seen=t
        self.previous_visible=confirmed
        peak=fusion.localization_peak
        report['localization_peak']=None if peak is None else peak.copy()
        if self.pending and fusion.csi and fusion.csi['score'] is not None:
            base=np.zeros(14)
            base[1:5]=fusion.csi['score'],report['p_presence_net'],report['p_person'],report['p_localization_net']
            base[10]=peak[3] if peak is not None else 0.
            base[13]=fusion.detection_score or 0.
            self.current=self.infer(dists,heading,robot,base)
            self.pending=False
        if self.current is None:return
        r=self.current
        # Preserve multiple tracks and recent line-of-sight memory. A Wi-Fi-only alert never creates an ID.
        eligible=not visible and len(people)<=1 and t-self.last_seen>fusion.FUNNEL_MEMORY_S
        active=eligible and (bool(people) or r['alert'])
        report['walk']=dict(r,active=active,standalone_regions=r['regions'].copy())
        if not active:return
        regions=r['regions']
        if people:
            regions=ws.alternatives(regions,people[0]['xy'])
            report['walk']['regions']=regions
        centre=regions[0]
        report['funnel']=ws.sector(r['heat'],centre-robot)

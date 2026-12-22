"""Optional simulator-only assistance for a stationary robot. No truth, navigation grid or scene inputs."""
from collections import deque
import json
import sys
import numpy as np
import torch
from models import walk_sensing as ws

class WalkAssist:
    def __init__(self,tx,mode='default',compare=False):
        self.tx=np.asarray(tx,float)[:2].copy()
        w=torch.load(ws.HOME/'listen.pt',map_location='cpu',weights_only=True)
        self.policy=json.loads((ws.HOME/'policy.json').read_text())['search']
        self.compare=None
        self.mode='default'
        self.experimental=None
        if mode!='default' and not compare:
            from models.temporal_search import StoppedSearch
            self.experimental=StoppedSearch(mode)
            self.policy=mode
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
        if compare:self.compare_models(mode)
        self.reset()

    def compare_models(self,mode):
        from search_compare import SearchCompare
        self.compare=SearchCompare(self.tx)
        self.baseline=None
        self.select(mode)

    def select(self,mode):
        self.compare.select_dual(mode=='t26')
        self.mode=mode
        self.experimental={'temporal':self.compare.temporal,'t10':self.compare.short}.get(mode)
        self.current=self.baseline if mode=='default' else self.compare.outputs.get(mode)

    def clear_scene(self):
        self.reset()
        self.last_seen=-np.inf
        self.previous_visible=False
        self.tracker_sector=None
        if self.compare is not None:self.compare.clear()

    def reset(self):
        self.baseline=None
        if self.compare is not None:self.compare.begin_stop()
        elif self.experimental is not None:self.experimental.reset()
        self.history=deque(maxlen=9)
        self.raw=None
        self.current=None
        self.interference=None
        self.pending=False

    def segment(self,data):
        # One descriptor per half-second. History never spans two different stops.
        if len(data)>=400:
            if self.experimental is not None or self.compare is not None:self.raw=data[-400:].copy()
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
        if self.experimental is not None and self.compare is None:
            blocked=self.interference>=self.guard_threshold
            if blocked:
                self.experimental.reset()
                return None
            result=self.experimental.observe(m,self.raw,self.tx-robot)
            temporal=self.policy=='temporal'
            if temporal:
                value=result['activity']
            threshold=result.get('threshold',self.threshold)
            return dict(wifi=wifi,fusion=value if temporal else fused,head='fusion' if temporal else self.head,
                        threshold=threshold,blocked=False,alert=self.assist and value>=threshold,
                        regions=robot+result['centres'],heat=result['heat'],origin=robot.copy(),
                        policy=self.policy,ranked=True,trust=result['trust'],windows=result['windows'])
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
        self.baseline=dict(wifi=wifi,fusion=fused,head=self.head,threshold=self.threshold,blocked=blocked,
                    alert=self.assist and not blocked and value>=self.threshold,
                    regions=robot+p[0],heat=heat[0],origin=robot.copy(),policy=self.policy,
                    ranked=self.rank is not None)
        if self.compare is not None:
            if blocked:self.compare.clear()
            else:self.compare.infer(self.sample_time,robot,m,self.raw,wifi,self.threshold,self.assist)
            if self.mode!='default':return self.compare.outputs.get(self.mode)
        return self.baseline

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
            self.sample_time=t
            self.current=self.infer(dists,heading,robot,base)
            self.pending=False
        self.tracker_sector=report.get('funnel')
        self.display(t,robot,fusion,report)

    def display(self,t,robot,fusion,report):
        report.pop('walk',None)
        report['funnel']=getattr(self,'tracker_sector',None)
        if self.current is None:return
        people=report['people']
        visible=any(q['status']=='LoS' for q in people)
        r=self.current
        # Preserve multiple tracks and recent line-of-sight memory. A Wi-Fi-only alert never creates an ID.
        eligible=not visible and len(people)<=1 and t-self.last_seen>fusion.FUNNEL_MEMORY_S
        active=eligible and (bool(people) or r['alert'])
        report['walk']=dict(r,active=active,standalone_regions=r['regions'].copy())
        if not active:return
        if r.get('sectors'):
            # The sectors and centers are one standalone prediction in the last
            # listen's frame. Keep tracker state separate, including its memory.
            report['funnel']=r['sectors'][0]
            return
        regions=r['regions']
        if people:
            regions=ws.alternatives(regions,people[0]['xy'])
            report['walk']['regions']=regions
        centre=regions[0]
        report['funnel']=ws.sector(r['heat'],centre-robot)

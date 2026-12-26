"""One display sector per detector track, or one for an active standalone alert.

Only the learned map, track predictions and robot pose enter. Geometry here
assigns display cells to their nearest track and never changes a detection.
"""
import numpy as np
from models.funnel import dynamic_funnel

COLORS=((255,160,64),(64,214,255),(255,64,170),(168,92,255))   # neon on the dark map (phantom_theme)

class TrackColors:
    """Window-local colors keyed by detector ID, independent of list order."""
    def __init__(self):
        self.active={}

    def assign(self,ids):
        keep={k:self.active[k] for k in ids if k in self.active}
        for k in sorted(set(ids)-keep.keys()):
            keep[k]=next((c for c in COLORS if c not in keep.values()),COLORS[len(keep)%len(COLORS)])
        self.active=keep
        return keep

def displayed(report,fusion,palette=None):
    robot=np.asarray(report['robot'])
    people=report.get('people',[])
    walk=report.get('walk',{})
    ids=[p['id'] if p.get('id') is not None else i+1 for i,p in enumerate(people)]
    colors=(palette or TrackColors()).assign(ids)
    if walk.get('active') and len(people)<=1:
        f=report.get('funnel')
        origin=walk['origin'] if walk.get('sectors') else robot
        delta=walk['regions'][0]-origin
        angle=float(np.arctan2(delta[1],delta[0]))
        dist=float(np.linalg.norm(delta))
        if f is None:
            f=dict(direction=angle,width_deg=12.,near=max(0.,dist-.2),far=dist+.2,state='track')
        if not walk.get('sectors'):
            f=dict(f,direction=angle,near=max(0.,min(f['near'],dist-1e-8)),far=max(f['far'],dist+1e-8))
        return [dict(f,origin=origin,track=people[0].get('id') if people else None,
                     color=colors[ids[0]] if ids else COLORS[0])]
    if not people:return []
    centers=np.array([p['xy'] for p in people])
    cells=getattr(fusion,'cells',None)
    belief=getattr(fusion,'belief',None)
    if cells is not None and belief is not None:
        owner=((cells[:,None,:2]-centers)**2).sum(2).argmin(1)
    else:owner=None
    result=[]
    for i,person in enumerate(people):
        delta=centers[i]-robot
        angle=float(np.arctan2(delta[1],delta[0]))
        dist=float(np.linalg.norm(delta))
        hidden=person['status']=='NLoS'
        f=None
        if hidden and len(people)==1 and report.get('funnel'):
            f=dict(report['funnel'])
        elif hidden and owner is not None:
            mask=owner==i
            if hasattr(fusion,'_blind'):mask=mask&fusion._blind
            f=dynamic_funnel(cells[:,:2],np.asarray(belief).ravel(),mask,robot,angle)
        if f is None:
            # A tracked peak may have no assigned map cells. Show only its marker band.
            f=dict(width_deg=20.,near=max(0.,dist-.4),far=dist+.4)
        # With no fresh hidden reading, keep the track visible without
        # representing its map-only sector as a fresh Wi-Fi measurement.
        if hidden:
            f.setdefault('state',(report.get('funnel') or {}).get('state','track'))
        track=ids[i]
        color=colors[track]
        f.update(direction=angle,near=max(0.,min(f['near'],dist-1e-8)),far=max(f['far'],dist+1e-8),
                 origin=robot,track=track,color=color)
        result.append(f)
    return result

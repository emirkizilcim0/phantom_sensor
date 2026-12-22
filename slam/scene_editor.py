"""Scene authoring only. Never pass these simulator checks to a prediction network."""
import numpy as np

def make_cycle(sim,xy,behavior,other_walks=(),start=0):
    def safe(q):
        return (sim.plan.known_free(q)&(sim.plan.clearance(q)>.4)&
                (np.linalg.norm(q-sim.pose[:2],axis=1)>.65)&
                (np.linalg.norm(q-sim.tx[:2],axis=1)>.45))
    if not safe(xy[None])[0]:
        raise ValueError('Choose open floor away from the robot, Tx and walls')
    if behavior=='Still':
        return xy[None]
    if behavior=='Breathe':
        cycle=xy+np.sin(2*np.pi*np.arange(400)/400)[:,None]*np.array([.006,0.])
        if not safe(cycle).all():raise ValueError('Move a little farther from the wall')
        return cycle
    if behavior!='Walk':raise ValueError('Unknown behavior')
    # A continuous out-and-back path starts at the clicked point.
    angles=np.arange(32)*np.pi/16
    dirs=np.stack([np.cos(angles),np.sin(angles)],axis=1)
    probes=xy+dirs[:,None]*np.linspace(0,3,451)[None,:,None]
    clear=safe(probes.reshape(-1,2)).reshape(32,-1)
    # A valid click can still put a new walker on a collision course.
    # Compare the first outbound leg at matching packet times.
    for walk in other_walks:
        other=walk[(start+np.arange(probes.shape[1]))%len(walk)]
        clear &= np.linalg.norm(probes-other,axis=2)>=.7
    length=clear.cumprod(axis=1).sum(1)
    route=probes[length.argmax(),:length.max()]
    if len(route)<120:raise ValueError('Walking needs 0.8 m clear of walls and other people')
    return np.concatenate([route,route[-2:0:-1]])

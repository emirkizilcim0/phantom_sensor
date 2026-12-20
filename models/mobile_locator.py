"""Offline and simulator adapter for the three-stop experiment. No UI changes."""
from collections import deque
from pathlib import Path
import numpy as np
import torch
from models.mobile_search import MobileSearch, XY
from models.temporal_search import load_decoder

class MobileLocator:
    """One fixed transmitter and up to three completed, consecutive four-second listens.

    Positions use a common SLAM frame in metres. Supply the robot-centred two-channel
    scan from models.walk_search.scan_map, rotated into the same map axes. This
    estimates regions conditional on a walking target being present. A new search,
    interrupted observations or a change of map frame require reset().
    """
    def __init__(self,transmitter,root=None):
        root=Path(root) if root is not None else Path(__file__).resolve().parents[1]/'slam_out/v6_next'
        self.encoder=torch.jit.load(str(root/'transfer_11/encoder.pt'),map_location='cpu').eval()
        self.decoder=load_decoder(root/'transfer_11')
        self.models=[]
        for state in torch.load(root/'transfer_12/models.pt',weights_only=True,map_location='cpu')['models']:
            net=MobileSearch()
            net.load_state_dict(state)
            self.models.append(net.eval())
        self.tx=np.asarray(transmitter,dtype=float).reshape(2).copy()
        if not np.isfinite(self.tx).all():raise ValueError('Expected fixed XY transmitter position')
        self.history=deque(maxlen=3)

    def reset(self):
        self.history.clear()

    @torch.inference_mode()
    def listen(self,end_seconds,robot,scan,amplitudes):
        robot=np.asarray(robot,dtype=float).reshape(2)
        if not np.isfinite(robot).all() or not np.isfinite(end_seconds):
            raise ValueError('Invalid pose or time')
        if self.history and end_seconds-self.history[-1][-1]<4.-1.e-6:
            raise ValueError('Use consecutive nonoverlapping listens in time order')
        image=torch.as_tensor(np.asarray(scan),dtype=torch.float32)
        x=torch.as_tensor(np.asarray(amplitudes),dtype=torch.float32)
        if image.shape!=(2,96,96) or x.shape!=(400,52) or not torch.isfinite(image).all() or not torch.isfinite(x).all() or (x<0).any():
            raise ValueError('Expected finite scan and 400 x 52 nonnegative amplitudes')
        tx=torch.tensor(self.tx-robot,dtype=torch.float32)[None]
        b,v,r,f,trust=self.encoder(image[None],x[None],tx)
        self.history.append((b,v,r,f,tx,float(end_seconds)))
        timeline=list(zip(*self.history))
        times=torch.tensor(timeline[-1],dtype=torch.float64)
        features=[torch.stack(a,1) for a in timeline[:-1]]
        logits=torch.stack([net(*features,(times-times[0]).float()[None])[0][:,-1] for net in self.models]).mean(0)
        picks,heat=self.decoder(logits,v)
        return dict(regions=robot+XY[picks[0].numpy()],probabilities=heat[0].numpy().copy(),
                    origin=robot.copy(),listens=len(self.history),last_gate=float(trust.item()))

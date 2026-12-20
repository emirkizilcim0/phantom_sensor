"""Check opt-in segmentation against the unmodified calling convention on a validation listen."""
import numpy as np
from t22_data import w,d,BASE,OUT
import robot_rx_interactive as live
import t8p2_render as h

def main():
    name=w.read(OUT/'val.json')[0]['name']
    a=np.load(BASE/'bend'/f'{name}_trip.npz')
    z=np.load(BASE/f'{name}.npz')
    expected=np.load(BASE/'bend'/f'{name}_radio.npz')['clean'][0,0]
    class Default(h.Driver):
        def send(self,msg):
            if msg[0]=='seg':assert len(msg)==3 and msg[2].shape==(50,52)
            super().send(msg)
    # Separate reference job starting at the exact endpoint with 50 packets
    # available after it, so no next trajectory can influence the check.
    walks=np.concatenate([a['paths'][0],np.repeat(a['paths'][0,-1:],50,axis=0)])
    driver=Default([(a['poses'][0],0,8,'default'),(a['poses'][0],399,1,'end')])
    np.random.default_rng=h.ZeroNoise
    try:live.csi_worker(driver,name,z['box'],[*a['tx'],w.sim.TX_HEIGHT],200000,5,[walks]*4)
    finally:np.random.default_rng=h._real
    assert driver.out['default'].shape==(400,52)
    for k,x,y in [('first 350',expected[:350],driver.out['default'][:350]),('final',expected[-1],driver.out['end'][0])]:
        drift=np.linalg.norm(x-y)/np.linalg.norm(y)
        print(k,float(drift))
        assert drift<1e-4
if __name__=='__main__':main()

"""Pre-test parity on the validation split only."""
from train import *
from walk_assist import WalkAssist
from models.csi_presence_free import ReferenceFreeCSI
if __name__=='__main__':
    torch.set_num_threads(2)
    raw=draw(get('val'),30117)
    scores=np.load(OUT/'val_scores.npz')
    lock=read(OUT/'lock.json')
    for k in (1,3):
        out=predict(raw,k,'cpu')
        expected=scores[f'B3c-{4*k}']
        print(k,'max CPU/GPU gap',float(abs(out-expected).max()),flush=True)
        gpu=predict(raw,k,'cuda')
        print('GPU reload max difference',float(abs(gpu-expected).max()),flush=True)
        assert np.allclose(gpu,expected,atol=1e-5)
        th=lock['thresholds']['Stop_B3c-4' if k==1 else 'Trip_B3c-12']
        print('CPU decisions disagree',int(((out.astype(float)>=th)!=(expected.astype(float)>=th)).sum()))
    for h,n,v in modes(dict(scores)):
        r=(v[1].astype(float)>=lock['thresholds'][h+'_'+n]).mean()
        print(n,h,'val false alarms',r,flush=True)
        assert r<=.05
    live=WalkAssist(np.array([0.,0.]),'mobile',compare=True)
    ref=ReferenceFreeCSI(V4)
    for y in range(2):
        for i in [0,13,31,44,89,101,117,127]:
            for j in range(3):
                w=raw[y,i,j]
                live.reset()
                live.sample_time=(3.99,10.99,20.24)[j]+i*30+y*4000
                for end in range(50,401,50):
                    live.segment(w[:end])
                ans=live.infer(np.full(360,2500.),0.,np.array([2.,2.]),np.zeros(16,np.float32))
                v=-1 if ans is None else ans['value']
                assert abs(v-scores['Orbit'][y,i,j])<1e-5
                assert abs(ref(w)[0]-scores['v4'][y,i,j])<1e-5
    print('PASS: both runtime baselines on 48 windows and validation calibration, four GPU checkpoint reloads')

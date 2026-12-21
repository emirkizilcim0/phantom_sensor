"""Diagnostic resampling only, thresholds fixed. No model selection."""
from train import *
if __name__=='__main__':
    torch.set_num_threads(3)
    data=get('test')
    lock=read(OUT/'lock.json')
    records=[]
    for seed in range(788511,788519):
        raw=draw(data,seed)
        scores,_=baselines(raw)
        for k in [1,3]:scores['B3c-'+str(k*4)]=predict(raw,k,'cuda')
        if seed==788511:
            with np.load(OUT/'primary_results.npz') as primary:
                for n,s in scores.items():assert np.allclose(primary[n],s,atol=.00001)
        stats={}
        for h,n,s in modes(scores):
            th=lock['thresholds'][h+'_'+n]
            z=(s[:,:,0] if h=='Stop' else s).astype(float)
            stats[h+'_'+n]=(z>=th).mean(-1).tolist()
        records.append(stats)
        print('noise seed',seed,flush=True)
    save(OUT/'sensitivity.json',records)
    for n in records[0]:
        a=np.array([r[n] for r in records])
        print(n, np.round([a.mean(0),a.min(0),a.max(0)],4).tolist())

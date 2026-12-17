"""CPU-only simulation inference bundle, with no path bank or target lookup at runtime."""
from pathlib import Path
import json
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from transfer_plan import OUT
import transfer_model as M

BUNDLE=OUT/'simulation_v6.pt'


class Predictor(nn.Module):
    def __init__(self,pairs,heads):
        super().__init__()
        self.pairs=nn.ModuleList([nn.ModuleList(pair) for pair in pairs])
        self.heads=nn.ModuleList(heads)
        self.register_buffer('grid',M.centres())

    def forward(self,amplitude,online_map,poses):
        # Three 100 Hz amplitude windows. Match the exact simulated AM1 pipeline.
        amp=amplitude.reshape(-1,3,250,4,52).mean(3)
        med=amp.flatten(-2).median(-1).values[...,None,None]
        x=torch.log(amp.clamp_min(1e-3)/med.clamp_min(1e-3))
        x=x-x.mean(-2,keepdim=True)
        noise=x.diff(dim=2).abs().flatten(-2).median(-1).values[...,None,None]+1e-6
        signal=(x/noise).clamp(-30,30).half().float()
        maps=F.avg_pool2d(online_map,4)
        heat=0.
        for v in range(4):
            p=poses
            a=maps
            sig=signal
            if v&1:
                a=a.flip(2)
                p=torch.stack([p[...,0],-p[...,1]],-1)
            if v&2:
                a=a.flip(3)
                p=torch.cat([p[:,:3].flip(1),p[:,3:4]],1)
                p=torch.stack([-p[...,0],p[...,1]],-1)
                sig=sig.flip(1)
            for ctx,radio in self.pairs:
                # Keep all leading dimensions dynamic during tracing of the shared-filter model.
                xy=self.grid[None].expand(p.shape[0],-1,-1)
                dif=(xy[:,:,None]-p[:,None])/4
                local=ctx.local(a).flatten(2).transpose(1,2)
                features=torch.cat([xy/4,dif.flatten(2),local],-1)
                h=radio.key(radio.enc(sig.flatten(0,1)).reshape(sig.shape[0],-1))
                delta=torch.bmm(radio.query(features),h[:,:,None]).squeeze(-1)*torch.sigmoid(radio.strength(h))
                logits=ctx.score(features).squeeze(-1)+delta
                heat=heat+M.to_canonical(logits,v).softmax(1)
        heat=heat/(4*len(self.pairs))
        scores=torch.stack([head(heat).sigmoid() for head in self.heads]).mean(0)
        return heat@self.grid,self.grid[scores.argmax(1)],heat.reshape(-1,24,24),scores.reshape(-1,24,24)


@torch.inference_mode()
def main():
    import transfer_train as T
    from region_readout import Readout
    from familiar_data import dyn
    torch.manual_seed(1910)
    torch.set_num_threads(2)
    pairs,heads=[],[]
    primary=json.loads((OUT/'choice.json').read_text())['primary']
    assert primary in ('shared','shared_aug')
    for seed in T.SEEDS:
        pair=[]
        for name in ['context',primary]:
            net=T.build(name)
            net.load_state_dict(torch.load(T.CK/f'{name}_{seed}.pt',weights_only=True,map_location='cpu')['weights'])
            pair.append(net)
        pairs.append(pair)
        head=Readout()
        head.load_state_dict(torch.load(OUT/'region'/f'head{seed}.pt',weights_only=True,map_location='cpu'))
        heads.append(head)
    model=Predictor(pairs,heads).eval()
    with np.load(OUT/'region/outputs.npz') as d:
        maps=torch.tensor(d['maps']).float()
        poses=torch.tensor(d['poses'])
        # Independently reproduce the entire non-CSI path for every saved region trial.
        ri=d['rows'][:,0].astype(int)
        ds=dict(poses=poses,maps=maps,ri=torch.arange(len(maps)))
        heats=torch.stack([T.predict(c,ds,T.prepare(ds),heat=True)[1] for c,_ in pairs]).mean(0)
        scores=torch.stack([h(heats).sigmoid() for h in heads]).mean(0)
        assert np.allclose(scores.numpy()[ri],d['context_pred'],atol=2e-5)
    amp=20*torch.rand(8,3,1000,52)
    args=(amp,maps,poses)
    traced=torch.jit.trace(model,tuple(x[:1] for x in args))
    assert not BUNDLE.exists()
    tmp=BUNDLE.with_suffix('.partial')
    traced.save(str(tmp))
    loaded=torch.jit.load(str(tmp),map_location='cpu')
    x=dyn(amp.reshape(8,3,250,4,52).mean(3)).half()
    ds.update(x=x)
    ref=torch.stack([T.predict(r,ds,T.prepare(ds,c),heat=True)[1] for c,r in pairs]).mean(0)
    est=loaded(*args)
    assert torch.allclose(est[2].flatten(1),ref,atol=1e-6)
    assert torch.allclose(est[0],ref@M.centres(),atol=1e-5)
    assert torch.equal(est[1],M.centres()[est[3].flatten(1).argmax(1)])
    for n in (1,3,8):
        inputs=tuple(x[:n] for x in args)
        assert all(torch.allclose(u,v,atol=1e-5) for u,v in zip(loaded(*inputs),model(*inputs)))
    reflected=poses.clone()
    reflected[:,:,1]*=-1
    mirror=loaded(amp,maps.flip(2),reflected)
    assert torch.allclose(est[2].flip(1),mirror[2],atol=1e-6)
    tmp.rename(BUNDLE)
    print('CPU inference, original predictions, batching and mirror checks passed',BUNDLE.stat().st_size)


if __name__=='__main__':
    main()

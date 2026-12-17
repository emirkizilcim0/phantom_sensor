"""Separate synthetic amplitude sweep. No spatial labels or natural model outputs used."""
import math
import numpy as np
import torch
import familiar_run as R
from familiar_plan import OUT
import learn2d as T
from e20_lab import dyn

LEVELS = [-20,-25,-30,-35,-40,-45]


def process(h,xy,phase,db,snr,gen):
    signal = T.cue(xy,phase,'new',dev='cuda') * (10**((db+20)/20))[:,None,None]
    mod = h*signal.to(h.dtype)
    amp = R.D.L.impair(h+mod,gen,snr)
    x = dyn(amp.reshape(-1,250,4,52).mean(2))
    return x, 10*torch.log10(mod.abs().square().mean((1,2))/h.abs().square().mean((1,2))+1e-25)


def main():
    R.configure_budget()
    folder = OUT/'strength'
    folder.mkdir(exist_ok=False)
    with R.GB.Budget('familiar01 synthetic strength',150) as bud:
        bud.watchdog()
        def background(part):
            with np.load(T.CACHE/f'bg_{part}.npz') as f:
                assert set(f['room'])==set(T.PART[part])
                return torch.as_tensor(f['h'],device='cuda')
        train,holdout = background('train'),background('holdout')
        models = {}
        for k in ('simple','v6enc'):
            net = T.build(k).cuda()
            ck = torch.load(T.CACHE/'ckpt'/k/'best.pt',weights_only=True,map_location='cpu')
            net.load_state_dict(ck['state'])
            models[k] = net.eval()
        torch.manual_seed(971)
        net = T.build('simple').cuda()
        opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.002,total_steps=3000,pct_start=.15)
        rng = torch.Generator(device='cuda').manual_seed(9821)
        generate = lambda shape: torch.rand(shape,dtype=torch.float64,device='cuda',generator=rng)
        for step in range(1,3001):
            h = train[torch.randint(len(train),(64,),device='cuda',generator=rng)]
            xy = generate((64,2))*10-5
            x,_ = process(h,xy,generate((64,3))*2*math.pi,generate((64,))*25-45,generate((64,))*15+15,rng)
            loss = torch.nn.functional.smooth_l1_loss(net(x)/5,xy.float()/5)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sch.step()
            if step%300==0:
                print(step,round(loss.item(),4),'remaining',round(bud.left()),flush=True)
                bud.check(30)
        torch.save(net.state_dict(),folder/'mixed_cnn.pt')
        models['mixed'] = net.eval()
        rng.manual_seed(72954)
        n = len(holdout)
        xy = generate((n,2))*10-5
        ph = generate((n,3))*2*math.pi
        snr = generate((n,))*15+15
        result = {}
        with torch.inference_mode():
            for strength in LEVELS+[None]:
                rng.manual_seed(193)
                outputs = {k:[] for k in models}
                power = []
                for i in range(0,n,64):
                    b = slice(i,i+64)
                    db = torch.full_like(snr[b],-math.inf if strength is None else strength)
                    x,level = process(holdout[b],xy[b],ph[b],db,snr[b],rng)
                    for k,model in models.items():
                        outputs[k].append(model(x))
                    power.append(level)
                out = {k:torch.cat(v) for k,v in outputs.items()}
                row = {'rms_db':float(torch.cat(power).median()) if strength is not None else None}
                for k,v in out.items():
                    errors = (v-xy).norm(dim=1).cpu().numpy()
                    row[k] = dict(median=float(np.median(errors)),within1=float(np.mean(errors<=1)))
                result[str(strength)] = row
                print(strength,row,flush=True)
                np.savez_compressed(folder/f'level_{strength}.npz',xy=xy.cpu().numpy(),
                                    **{k:v.cpu().numpy() for k,v in out.items()})
        R.save_json(folder/'curve.json',result)


if __name__=='__main__':
    main()

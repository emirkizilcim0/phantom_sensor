"""Train the familiar-room diagnostic. Run once in a new output directory."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import familiar_data as D
from familiar_plan import OUT, BASE
import gpu_budget as GB
import model_v6 as V6

KINDS = ['geometry','map','simple','v6','noperson']
STEPS = 1500
SEED = 41006
CHECK = OUT/'models'


def save_json(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, indent=2)


class Localizer(nn.Module):
    """Position and within-room ranking from one modality. Class head is training-only."""
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind=='geometry':
            size = 11
        elif kind=='map':
            self.encoder = nn.Sequential(nn.Conv2d(3,16,5,2,2), nn.GELU(), nn.Conv2d(16,24,3,2,1),
                                         nn.GELU(), nn.AdaptiveAvgPool2d((5,5)))
            size = 24*25
        elif kind=='v6':
            self.encoder = V6.CSIEncoder()
            size = 64*3
        else:
            self.encoder = nn.Sequential(nn.Conv1d(52,64,5,padding=2),nn.GELU(),
                                         nn.Conv1d(64,64,5,padding=4,dilation=2),nn.GELU(),
                                         nn.Conv1d(64,64,5,padding=8,dilation=4),nn.GELU())
            size = 128*3
        self.pool = nn.Sequential(nn.Linear(size,128),nn.LayerNorm(128),nn.GELU(),
                                  nn.Linear(128,96),nn.GELU())
        self.xy = nn.Linear(96,2)
        self.identity = nn.Linear(96,10*32)

    def forward(self,x):
        if self.kind=='map':
            x = self.encoder(x).flatten(1)
        elif self.kind=='v6':
            signal = x.flatten(0,1)
            x = self.encoder(signal,signal.new_zeros(len(signal),32)).reshape(len(x),-1)
        elif self.kind!='geometry':
            z = self.encoder(x.flatten(0,1).transpose(1,2))
            x = torch.cat((z.mean(2),z.std(2)),1).reshape(len(x),-1)
        z = self.pool(x)
        return 4*self.xy(z), self.identity(z).reshape(-1,10,32)


def features(ds, model, ids, key=None):
    if model.kind=='map':
        return ds['map'][ds['ri'][ids]]
    if model.kind=='geometry':
        return ds['geometry'][ds['ri'][ids]]
    return ds[key or ('off' if model.kind=='noperson' else 'x')][ids]


@torch.no_grad()
def predict(model, ds, key=None):
    model.eval()
    return torch.cat([model(features(ds,model,slice(i,i+64),key))[0]
                      for i in range(0,len(ds['ri']),64)]).cpu().numpy()


def schedule(tr):
    rng = np.random.default_rng(SEED)
    batches = np.empty((STEPS,48),int)
    # Twelve groups of four different positions in a room on each gradient step.
    for i,room in enumerate(D.NAMES):
        q = tr['q'].cpu().numpy()
        r = tr['ri'].cpu().numpy()
        cells = np.stack([np.flatnonzero((r==i)&(q==j)) for j in D.SPLIT[room]['train']])
        if i == 0:
            ids = rng.integers(10,size=(STEPS,12))
        k = int((ids==i).sum())
        idx = rng.random((k,len(cells))).argsort(1)[:,:4]
        batches.reshape(-1,12,4)[ids==i] = cells[idx,rng.integers(cells.shape[1],size=(k,4))]
    return torch.as_tensor(batches,device=tr['ri'].device)


def fit(kind, tr, va, batches, budget):
    torch.manual_seed(SEED)
    net = Localizer(kind).to(tr['ri'].device)
    opt = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.002)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.001,total_steps=STEPS,pct_start=.1)
    best, history = 1e9, []
    start = time.monotonic()
    ix = torch.arange(48,device=batches.device)
    for step,ids in enumerate(batches,1):
        net.train()
        xy, logits = net(features(tr,net,ids))
        truth = tr['tgt'][ids]
        err = xy-truth
        rel = err.reshape(-1,4,2)
        loc = F.smooth_l1_loss(err,torch.zeros_like(err))
        pair = F.smooth_l1_loss(rel,rel.roll(1,1))
        cls = F.cross_entropy(logits[ix,tr['ri'][ids]],tr['q'][ids])
        loss = loc + .6*pair + .10*cls
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 3)
        opt.step()
        sch.step()
        if step%150 == 0:
            budget.check(12)
            val = np.linalg.norm(predict(net,va)-va['tgt'].cpu().numpy(),axis=1)
            score = float(np.median(val))
            assert np.isfinite(score) and torch.isfinite(loss)
            history.append(dict(step=step, val=score, loss=float(loss.detach()), seconds=time.monotonic()-start))
            if score < best:
                best = score
                torch.save(dict(state=net.state_dict(),step=step,val=score,kind=kind),CHECK/f'{kind}.pt')
            if step in (150,750,1500):
                print(kind,step,round(score,3),'remaining',round(budget.left()),flush=True)
    save_json(OUT/f'curve_{kind}.json',history)
    return best


def run():
    data, stats = D.preflight()
    for p in (OUT/'PROTOCOL.md',OUT/'split.json',*[Path(__file__).with_name(n+'.py') for n in
            ['familiar_plan','familiar_data','familiar_run','gpub_lib','model_v6','gpu_budget']]):
        stats[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    CHECK.mkdir(exist_ok=False)
    save_json(OUT/'setup.json',stats)
    with GB.Budget('familiar01 natural training and evaluation',150) as bud:
        bud.watchdog()
        bank = D.L.Bank(data,'cuda')
        sim = D.ThreeStops(bank,'cuda')
        def build(part):
            ds = sim.generate(data,part,bud)
            ds['geometry'] = torch.cat((bank.stops[:,:3].flatten(1)/5,bank.tx/5,bank.t_end[:,:3]/60),1)
            ds['map'] = bank.maps[:,2].float()
            return ds
        tr,va = build('train'),build('val')
        batches = schedule(tr)
        result = {}
        for k in KINDS:
            bud.check(45)
            result[k] = fit(k,tr,va,batches,bud)
        primary = min(('simple','v6'),key=result.get)
        baseline = min(('geometry','map'),key=result.get)
        save_json(OUT/'selection.json',dict(val=result,primary=primary,baseline=baseline))
        print('frozen selection',primary,baseline,result,flush=True)
        mean = tr['tgt'].mean(0).cpu().numpy()
        centers = torch.stack([tr['tgt'][tr['ri']==i].mean(0) for i in range(10)]).cpu().numpy()
        del tr,va,batches
        torch.cuda.empty_cache()
        for part in ('l1','l2'):
            ds = build(part)
            pred = {k:ds[k].cpu().numpy() for k in ('rows','tgt','alt','peak')}
            pred['roommean'] = centers[pred['rows'][:,0].astype(int)]
            pred['globalmean'] = np.tile(mean,(len(pred['rows']),1))
            for k in KINDS:
                net = Localizer(k).cuda()
                net.load_state_dict(torch.load(CHECK/f'{k}.pt',map_location='cpu',weights_only=True)['state'])
                pred[k] = predict(net,ds)
                if k in ('simple','v6'):
                    for key in ('off','swap'):
                        pred[k+'_'+key] = predict(net,ds,key)
            assert all(np.isfinite(a).all() for a in pred.values())
            np.savez_compressed(OUT/f'{part}.npz',**pred)
            del ds
            print(part,'saved, remaining',round(bud.left()),flush=True)
        torch.cuda.synchronize()


def configure_budget():
    GB.CAP_S, GB.PHASE_CAP_S = 900., None
    GB.LEDGER,GB.HEART = OUT/'gpu.jsonl',OUT/'.heartbeat.json'


if __name__=='__main__':
    configure_budget()
    run()

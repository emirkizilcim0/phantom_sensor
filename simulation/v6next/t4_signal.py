"""Reference-free signal features and separate train/validation/test simulation.
The IQ projection and generic spectral summaries use just the current stop's packets.
The simulator's empty channel is used exclusively to synthesize measurements.
"""
import numpy as np
import torch
import t2_lib as TL
from t3_data import rooms_for,Breathing
from t4_rooms import OUT,PREV,read,save,budget
from t4_floor import Screen,S

def iq_stream(h):
    # Align common packet phase within a listen, then remove common gain and linear phase drift.
    u=h/h.abs().square().mean(-1,keepdim=True).sqrt().clamp_min(1e-7)
    ref=u[:,:1]
    for _ in range(2):
        f=(u*ref.conj()).mean(-1,keepdim=True)
        z=u*(f.conj()/f.abs().clamp_min(1e-7))
        ref=z.mean(1,keepdim=True)
    e=ref/ref.norm(dim=-1,keepdim=True).clamp_min(1e-7)
    k=torch.linspace(-1,1,52,device=h.device)
    slope=e*k
    slope=slope-(slope*e.conj()).sum(-1,keepdim=True)*e
    slope=slope/slope.norm(dim=-1,keepdim=True).clamp_min(1e-7)
    z=z-ref
    z=z-(z*e.conj()).sum(-1,keepdim=True)*e
    z=z-(z*slope.conj()).sum(-1,keepdim=True)*slope
    return torch.cat([z.real,z.imag],-1)

def summary(z):
    # Frequency/time summaries preserve coherent changes and scale without an empty trial.
    x=z-z.mean(1,keepdim=True)
    scale=x.diff(dim=1).square().mean((1,2)).clamp_min(1.e-10).sqrt()
    x=x/scale[:,None,None]
    spec=torch.fft.rfft(x,dim=1,norm='ortho')[:,1:41]
    power=spec.abs().square().mean(-1)
    feat=[scale.log()[:,None],power[:,:12],power.mean(1,keepdim=True),power.amax(1,keepdim=True)]
    for n in (10,25,50,100,200):
        a=x.view(len(x),-1,n,x.size(-1)).mean(2)*n**.5
        e=a.square().mean(-1)
        feat.extend([e.mean(1,keepdim=True),e.max(1,keepdim=True).values,
                     (a[:,1:]*a[:,:-1]).mean((1,2))[:,None]])
        if n>=25:
            cov=(a@a.transpose(1,2))/a.shape[-1]
            feat.append(cov.square().mean((1,2))[:,None])
    f=torch.cat(feat,1)
    return torch.asinh(f)

def feature(iq):
    x=iq.to(torch.complex64)
    a=x.abs()
    amp=a/a.square().mean(-1,keepdim=True).sqrt().clamp_min(1e-7)
    return torch.cat([summary(iq_stream(x)),summary(amp)],1).view(-1,5,68)

def rooms(part):
    if part=='new':return rooms_for('new',root=OUT,manifest='rooms.json')
    r=rooms_for(part)
    if part=='train':r+=rooms_for('extra',root=OUT,manifest='rooms.json')
    return r

def view(r):
    return S.center(r['maps'][-1],r['stops'][2,0])

@torch.no_grad()
def placement(rr):
    maps,d=zip(*map(view,rr))
    screen=Screen()
    base,ground=screen.encode(torch.tensor(np.stack(maps)).float())
    p,logits=screen.candidates(base,ground,read(OUT/'floor_selection.json')['weight'])
    return dict(proposals=p.numpy()+np.stack(d)[:,None],prior=logits.numpy(),
                old=S.sequence(screen.maps,base).numpy()+np.stack(d)[:,None],st=np.stack([r['stops'] for r in rr]),
                tx=np.stack([r['tx'] for r in rr]),names=np.array([r['room'] for r in rr]))

@torch.no_grad()
def simulate(sim,bs,rows,seed,extra):
    b=sim.b
    dev=sim.dev
    rt=torch.tensor(rows,device=dev)
    ri,q,donor=rt[:,:3].long().T
    gen=lambda j:torch.Generator(device=dev).manual_seed(seed+j)
    modes=[TL.MODES[int(t)] for t in rows[:,3]]
    delta=TL.L.motion(modes,sim.n,gen(0),len(rows),dev)
    delta*= (.06/delta.norm(dim=-1).amax(1).clamp_min(.06))[:,None,None]
    h0=b.empty[ri,:,None].expand(-1,-1,1000,-1)
    def receive(h,snr):
        samples=TL.L.impair(h.flatten(0,1),gen(1),snr.repeat_interleave(5),return_iq=True)
        return feature(samples)
    h=h0+sim.clean(ri,q,rt[:,4],delta)
    snr=rt[:,5]
    v={'natural':receive(h,snr)}
    # Diagnostic modulation only, added before receiver impairments. Excluded from natural training.
    distances=(b.pos[ri,q,None]-b.stops[ri]).square().sum(2)
    depth=.008+.16*torch.exp(-distances/12.)
    pattern=(torch.arange(52,device=dev)%2)*2-1
    ph=torch.rand(len(rows),1,1,device=dev,generator=gen(3))
    mod=(torch.sin(2*torch.pi*(.006*torch.arange(1000,device=dev)+ph))*depth[:,:,None])
    v['plant']=receive(h*(1+mod[:,:,:,None]*pattern),snr)
    if extra:
        v['off']=receive(h0,snr)
        v['hi']=receive(h,torch.full_like(snr,35.))
        bs.set_motion(rows,seed)
        v['b3']=receive(h0+bs.clean(ri,q,rt[:,4],delta),snr)
        v['swap']=receive(h0+sim.clean(ri,donor,rt[:,4],delta),snr)
    return v

def generate(part,clock):
    dst=OUT/f'{part}.npz'
    assert not dst.exists()
    torch.set_num_threads(2)
    rr=rooms(part)
    out=placement(rr)
    b=TL.L.Bank(rr,'cuda')
    draws,seed={'train':(16,271213),'val':(12,435190),'new':(8,810722)}[part]
    rows=TL.schedule(b,rr,draws,seed)
    out['rows']=rows
    out['y']=np.stack([rr[int(i)]['positions'][int(q)] for i,q in rows[:,:2]])
    out['donor']=np.stack([rr[int(i)]['positions'][int(u)] for i,u in rows[:,[0,2]]])
    assert np.min(np.linalg.norm(out['y']-out['donor'],axis=1))>=.99999
    sim=TL.Sim(b)
    test=part=='new'
    bs=Breathing(b) if test else None
    v={}
    for j in range(0,len(rows),24):
        if j%960==0:
            print(part,j,len(rows),round(clock.check(20)),flush=True)
        z=simulate(sim,bs,rows[j:j+24],seed+23*j,test)
        for k,t in z.items():v.setdefault(k,[]).append(t)
    for k,l in v.items():
        a=torch.cat(l).cpu().numpy()
        assert np.isfinite(a).all() and a.shape==(len(rows),5,68)
        out[k]=a
    with dst.open('xb') as f:np.savez_compressed(f,**out)
    print('saved',part,len(rows),flush=True)

if __name__=='__main__':
    import sys
    part=sys.argv[1]
    assert part in ('train','val','new')
    if part=='new':assert (OUT/'rank_selection.json').exists()
    with budget().Budget('T4 signals '+part,dict(train=240,val=36,new=210)[part]) as c:
        c.watchdog()
        generate(part,c)

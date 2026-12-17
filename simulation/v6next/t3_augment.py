"""Training-only LiDAR augmentation from independent procedural layouts.
Sample real hidden target coordinates in training scenes, never use a map formula as a teacher."""
import numpy as np
from scipy.ndimage import distance_transform_edt
from multiprocessing import Pool
from t3_rooms import OUT,pb,digest,read

def view(m,rng,*,with_floor=False):
    h,w=m['occ'].shape
    size=rng.choice([140,200])
    a,b=rng.integers(0,h-size),rng.integers(0,w-size)
    sl=np.s_[a:a+size,b:b+size]
    occ=m['occ'][sl].copy()
    occ[[0,-1]]=True
    occ[:,[0,-1]]=True
    free=m['floor'][sl]&~occ
    gap=distance_transform_edt(free)*.05
    cells=np.argwhere(gap>.36)[:,::-1]
    if len(cells)<200:return
    start=cells[rng.integers(len(cells),size=200)]+.5
    ang=rng.uniform(0,2*np.pi,len(start))
    u=np.stack([np.cos(ang),np.sin(ang)],1)
    v=np.stack([-u[:,1],u[:,0]],1)
    s=rng.uniform(20,40,len(start))
    path=start[:,None]+(s[:,None]*u)[:,None]*np.linspace(-1,1,50)[None,:,None]
    ok=((path.min((1,2))>=0)&(path.max((1,2))<size))
    i,j=np.clip(path.astype(int),0,size-1).transpose(2,0,1)
    for k in np.flatnonzero(ok&(gap[j,i]>.285).all(1))[:16]:
        c=start[k];frame=np.stack([u[k],v[k]])
        bot=np.array([c-s[k]*u[k],c,c+s[k]*u[k]])
        offsets=[]
        for pos in bot[[0,2]]:
            for r in (20,16,12,9,6):
                p=pos+np.arange(1,r+1)[None,:,None]*v[k]*np.array([1,-1])[:,None,None]
                g=(p.min((1,2))>=0)&(p.max((1,2))<size)
                ip,jp=np.clip(p.astype(int),0,size-1).transpose(2,0,1)
                choices=np.flatnonzero(g&(gap[jp,ip]>.285).all(1))
                if len(choices):
                    offsets.append(p[choices[0],-1])
                    break
        if len(offsets)<2:continue
        st=np.stack([bot[0],offsets[0],c,offsets[1],bot[2]])
        path=np.concatenate([np.linspace(a,b,45) for a,b in zip(st,st[1:])])
        if path.min()<0 or path.max()>=size:continue
        ip,jp=path.astype(int).T
        if np.min(gap[jp,ip])<.285:continue
        break
    else:return
    # Reduced training map from 5 listens and 4 midpoints, 360 beams each. No target in scan.
    scans=np.concatenate([st,(st[:-1]+st[1:])/2])
    rad=np.arange(360)*np.pi/180
    dirs=np.stack([np.cos(rad),np.sin(rad)],1)
    z=np.arange(2.4,size*1.42,.9)
    step=z[:,None,None]*dirs
    # Index ray intersections in a padded exterior.
    ranges=[]
    for p in scans:
        ix,iy=np.clip((step+p).astype(np.int32),0,size-1).transpose(2,0,1)
        ranges.append(z[occ[iy,ix].argmax(0)])
    ranges=np.stack(ranges)
    # Sample uniformly on eligible floor. Bound target discs against the training scans.
    candidates=cells[rng.integers(len(cells),size=384)]+.5
    dist=np.linalg.norm(candidates-c,axis=1)
    candidates=candidates[(dist>20)&(dist<120)]
    for pos,rs in zip(scans,ranges):
        d=candidates-pos
        if len(d)<6:return
        # Analytic ray vs training disc for the nearest angular samples.
        mid=np.rint(np.arctan2(d[:,1],d[:,0])*180/np.pi).astype(int)
        samples=(mid[:,None]+np.arange(-20,21))%360
        proj=(dirs[samples]*d[:,None]).sum(-1)
        disc=7**2-(d*d).sum(-1)[:,None]+proj**2
        seen=((disc>0)&(proj-np.sqrt(disc.clip(min=0))<rs[samples])).any(1)
        candidates=candidates[~seen]
    if len(candidates)<6:return
    # Cell centres with minimum 40 cm spacing.
    chosen=[]
    for p in candidates:
        if chosen and ((np.array(chosen)-p)**2).sum(1).min()<64:continue
        chosen.append(p)
        if len(chosen)==32:break
    if len(chosen)<6:return
    y=(np.array(chosen)-c)@frame.T*.05
    img=np.zeros((2,96,96),np.uint8)
    def mark(p,ch):
        ij=((p-c)@frame.T/3+48).astype(int)
        ij=ij[(ij.min(1)>=0)&(ij.max(1)<96)]
        img[ch,ij[:,1],ij[:,0]]=1
    for p,rs in zip(scans,ranges):
        samples=step[::2]
        mark(p+samples[z[::2,None]<rs],1)
    hits=scans[:,None]+dirs*(ranges+rng.normal(0,.2,ranges.shape))[:,:,None]
    mark(hits.reshape(-1,2),0)
    img[1]*=1-img[0]
    y0=np.full((32,2),np.nan,np.float32)
    y0[:len(y)]=y
    if with_floor:  # Optional training labels for T4. No change to T3 maps or RNG.
        ax=(np.arange(24)-11.5)*12.
        xy=np.stack(np.meshgrid(ax,ax),-1)@frame+c
        i,j=np.floor(xy).astype(int).transpose(2,0,1)
        inside=(i>=0)&(j>=0)&(i<size)&(j<size)
        i=i.clip(0,size-1);j=j.clip(0,size-1)
        return img,y0,np.stack([inside&free[j,i],inside&(gap[j,i]>.36)])
    return img,y0

def job(i):
    seed=523000+i
    m,_=pb.build(seed,v2=(i%5==0))
    rng=np.random.default_rng(seed+5200)
    rows=[]
    for j in range(10):
        r=view(m,rng)
        if r is not None:rows.append(r)
        if len(rows)==6:break
    return digest(m['occ']),rows

if __name__=='__main__':
    known={d['digest'] for d in read(OUT/'new.json').values()}
    xs,ys,ids=[],[],[]
    with Pool(4) as pool:
        for i,(h,rows) in enumerate(pool.imap(job,range(256))):
            assert h not in known
            known.add(h)
            for x,y in rows:
                xs.append(x);ys.append(y);ids.append(523000+i)
            if (i+1)%32==0:print(i+1,len(xs),flush=True)
    np.savez_compressed(OUT/'scenes.npz',maps=np.stack(xs),labels=np.stack(ys),seed=np.array(ids))
    print(len(xs),len(set(ids)),np.isfinite(np.stack(ys)[:,:,0]).sum())

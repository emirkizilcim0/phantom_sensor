"""T31 adds a nonoverlapping fourth listen at the last stop. Isolated D: cache."""
import sys,subprocess
from multiprocessing import Pool
import t24_data as a
from t24_data import g,w,np
from t23_data import aligned,norm,robot,m,N,SCHEDULE,cKDTree
BASE=a.BASE.parent/'transfer_31'
OUT=a.OUT.parent/'transfer_31'
DEV=BASE.parent/'transfer_23'
START=np.array([0,700,1625,2025])
JOBS=[(0,0),(1,1),(2,2),(2,3)]
a.BASE=g.BASE=g.d.BASE=g.d.d.BASE=BASE
a.OUT=g.OUT=OUT
a.AREA=g.d.d.AREA=w.sim.AREA_DIR=BASE/'areas'
a.SIZES=(12.,12.5,13.)

def source(name):
    return DEV if name.startswith(('W9_21','W9_22')) else BASE

def visible(win, p, angle, turn, q, beams):
    """Count samples at scheduled 5.5 Hz scans (moving and stationary robots) where a beam meets the body."""
    seen = 0
    for u in np.arange(0, 24.25, 1 / 5.5):
        for xy, h in [robot(p, angle, turn, u), (p[-1], 0.)]:
            ranges, dirs = beams(*xy, h)
            delta = q[:, int(u * 100)] - xy
            proj = delta @ dirs.T
            t = np.clip(proj, .12, ranges)
            seen += int(((delta ** 2).sum(1)[:, None] - 2 * proj * t + t * t < .36 ** 2).any(1).sum())
    return seen



def ordinary_walks(win, mask, pos, rng):
    paths = []
    for _ in range(200):
        q = m.walk_long(mask, win, rng, pos, 25)
        if q is None:
            continue
        q = q[:2425]
        if any(norm(q[-1] - a[-1]) < .85 for a in paths):
            continue
        paths.append(q)
        if len(paths) == N:
            return np.stack(paths)


def matched_walks(win, mask, pos, end, tx, rng):
    sample = rng.permutation(pos)[:1600]
    v = sample - end
    ids = cKDTree(np.c_[norm(v), norm(sample - tx)]).query_pairs(.4999, p=np.inf, output_type='ndarray')
    if not len(ids):
        return
    a, b = ids.T
    ids = ids[(v[a] * v[b]).sum(1) < 0]
    paths = []
    for i, j in rng.permutation(ids)[:120]:
        if paths and norm(sample[[i, j], None] - np.array([p[-1] for p in paths])).min() < .55:
            continue
        pair = []
        for k in rng.permutation([i, j]):
            q = m.walk_long(mask, win, rng, sample[[k]], 25)       # generated backwards from the endpoint
            if q is None:
                break
            pair.append(q[:2425][::-1])
        if len(pair) == 2 and aligned(np.stack(pair), end, tx).all():
            paths.extend(pair)
        if len(paths) == N:
            return np.stack(paths)



g.visible=visible
g.ordinary_walks=ordinary_walks
g.matched_walks=matched_walks

def audit(r):
    name=r['name'];root=source(name)
    w.sim.AREA_DIR=root/'areas'
    with np.load(root/(name+'.npz')) as z,np.load(BASE/(name+'_trip.npz')) as trip:
        p,q=trip['poses'],trip['paths']
        win=w.sim.load_window(name,z['box'])
        assert g.d.d.digest(win.occ)==r['window_hash']
        assert q.shape==(8,2425,2) and np.allclose(p[-1],z['s'])
        legs=np.diff(p,axis=0)
        assert np.allclose(norm(legs),1) and abs(legs[0]@legs[1])<1e-9
        assert m.ok_pts(win,z['clear'],np.vstack([m.leg(x,y,.005) for x,y in zip(p,p[1:])]),.30).all()
        speed=norm(np.diff(q,axis=1))*100
        assert speed.min()>.549 and speed.max()<.901 and g.collisions(win,q)==0
        assert visible(win,p,float(trip['angle']),float(trip['turn']),q,g.beam_cache(win))==0
        if root==DEV:
            with np.load(DEV/(name+'_trip.npz')) as old:
                assert np.array_equal(q[:,:2025],old['paths'])
        elif r['kind']=='matched':assert aligned(q,p[-1],trip['tx']).all()

def extend(r):
    name=r['name'];dst=BASE/(name+'_trip.npz')
    if not dst.exists():
        w.sim.AREA_DIR=DEV/'areas'
        with np.load(DEV/(name+'_trip.npz')) as arr:trip=dict(arr)
        with np.load(DEV/(name+'.npz')) as z:
            win=w.sim.load_window(name,z['box'])
            p=trip['poses'];end=p[2]
            loc=np.argwhere(z['clear']>.45)
            pos=win.origin+(loc[:,::-1]+.5)*win.res
            valid=norm(pos-end)<6.25
            mask=np.zeros_like(z['clear'],bool)
            loc=loc[valid][g.d.hidden(win,[end],pos[valid],.47)]
            mask[tuple(loc.T)]=True
        rng=np.random.default_rng([r['seed'],31])
        paths=[]
        for prefix in trip['paths']:
            for attempt in range(60):
                q=m.walk_long(mask,win,rng,prefix[-1:],5)
                if q is None:continue
                suffix=q[1:401]
                if g.collisions(win,suffix):continue
                path=np.concatenate([prefix,suffix])
                if visible(win,p,float(trip['angle']),float(trip['turn']),path[None],g.beam_cache(win)):continue
                paths.append(path)
                break
            else:raise RuntimeError((name,len(paths),'extension'))
        trip['paths']=np.stack(paths)
        g.d.d.save(dst,**trip)
    audit(r)
    return name

def render(row, schedule=SCHEDULE, tag='radio', jobs=JOBS):
    import robot_rx_interactive as live
    import t8p2_render as h
    name = row['name']
    dst = BASE / f'{name}_{tag}.npz'
    if dst.exists():
        return False
    a = np.load(BASE / f'{name}_trip.npz')
    z = np.load(source(name) / f'{name}.npz')
    p = a['poses']
    queue = [(p[s], int(j * 2425 + START[k]), len(schedule), f'{n}_{j}') for n, (s, k) in enumerate(jobs) for j in range(N)]
    placed = {}

    class AuditDriver(h.Driver):
        def send(self, msg):
            if msg[0] == 'seg':
                n = len(self.segs)
                assert msg[3] == self.cur[1] + sum(schedule[:n]) and msg[2].shape == (schedule[n], 52)
                placed.setdefault(self.cur[3], []).append(msg[3])
            super().send(msg)

        def recv(self):
            if self.cur is not None:
                self.out[self.cur[3]] = np.concatenate(self.segs)[:400]
            if not self.jobs:
                return None
            self.cur = self.jobs.pop(); self.segs = []
            return ('start', self.cur[0], self.cur[1], [True, False, False, False], self.cur[3])

    driver = AuditDriver(queue)
    np.random.default_rng = h.ZeroNoise
    try:
        live.csi_worker(driver, name, z['box'], [*a['tx'], w.sim.TX_HEIGHT], 200000, 5,
                        [a['paths'].reshape(-1, 2)] * 4, packet_schedule=schedule)
    finally:
        np.random.default_rng = h._real
    keys = [q[-1] for q in queue]
    clean = np.stack([driver.out[k] for k in keys]).reshape(len(jobs), N, 400, 52)
    empty = np.stack([driver.empty[k] for k in keys]).reshape(len(jobs), N, 52)
    last = np.array([placed[k][-1] for k in keys]).reshape(len(jobs), N)
    assert np.isfinite(clean).all() and (empty.mean(-1) > 0).all()
    assert (last == np.array([[j * 2425 + START[k] + 399 for j in range(N)] for _, k in jobs])).all()
    g.d.d.save(dst, clean=clean.astype(np.float32), empty=empty.astype(np.float32),
             positions=np.stack([p[s] for s, _ in jobs]), listens=np.array([k for _, k in jobs]),
             anchors=np.cumsum(schedule) - np.array(schedule), last=last)
    return True




def validate(row):
    name=row['name'];new=source(name)==BASE
    indices=[0,1,2,3] if new else [3]
    with np.load(BASE/(name+'_radio.npz')) as x,np.load(BASE/(name+'_trip.npz')) as z:
        assert np.array_equal(z['poses'][[JOBS[k][0] for k in indices]],x['positions'])
        assert np.array_equal(x['anchors'],np.cumsum(SCHEDULE)-SCHEDULE)
        assert np.array_equal(x['last'],(START[indices]+399)[:,None]+np.arange(8)*2425)
        assert x['clean'].shape==(len(indices),8,400,52) and np.isfinite(x['clean']).all()
        assert np.isfinite(x['empty']).all() and (x['empty'].mean(-1)>0).all()

def batches(rows,part):
    for i in range(0,len(rows),4):
        chunk=rows[i:i+4]
        if all((BASE/(r['name']+'_radio.npz')).exists() for r in chunk):
            for r in chunk:validate(r)
        else:subprocess.run([sys.executable,'-B',__file__,part,str(i)],check=True)

def development(part):
    rows=w.read(OUT.parent/'transfer_23'/(part+'.json'))
    if not (OUT/('audit_'+part+'.json')).exists():
        with Pool(3) as pool:pool.map(extend,rows)
        w.save(OUT/(part+'.json'),rows)
        w.save(OUT/('audit_'+part+'.json'),dict(buildings=len(rows),walks=len(rows)*8,visible=0,intersections=0))
    batches(rows,part)

def prepare(part):
    path=OUT/(part+'.json')
    start,n,kind={'test':(52001,36,'ordinary'),'matched':(54001,18,'matched')}[part]
    seen=g.seen_ids()
    if part=='matched':
        for r in w.read(OUT/'test.json'):seen.update([r['seed'],r['digest'],r['window_hash']])
    if not path.exists():
        need={s:n//3 for s in a.SIZES}
        rows=[]
        with Pool(3,maxtasksperchild=16) as pool:
            for r in pool.imap(g.candidate,[(i,kind) for i in range(start,start+1900)]):
                if not r:continue
                size=a.width(int(r['name'][3:]))
                keys=[r[k] for k in ('seed','digest','window_hash')]
                if not need[size] or seen.intersection(keys):continue
                seen.update(keys);need[size]-=1;rows.append(dict(r,size=size))
                if len(rows)%3==0:print(part,len(rows),need,flush=True)
                if len(rows)==n:break
        assert len(rows)==n
        w.save(path,rows)
    rows=w.read(path)
    assert len(rows)==n
    if not (OUT/('audit_'+part+'.json')).exists():
        with Pool(3) as pool:pool.map(audit,rows)
        for r in rows:
            with np.load(BASE/(r['name']+'.npz')) as z:
                assert np.allclose(np.array(z['clear'].shape)*z['res'],r['size'])
        w.save(OUT/('audit_'+part+'.json'),dict(buildings=n,walks=8*n,visible=0,intersections=0))

    batches(rows,part)

if __name__=='__main__':
    assert (OUT/'PLAN.md').exists()
    a.AREA.mkdir(exist_ok=True,parents=True)
    if len(sys.argv)==1:
        for part in ('train','val'):development(part)
        for part in ('test','matched'):prepare(part)
    else:
        for r in w.read(OUT/(sys.argv[1]+'.json'))[int(sys.argv[2]):int(sys.argv[2])+4]:
            root=source(r['name'])
            w.sim.AREA_DIR=root/'areas'
            render(r,jobs=JOBS if root==BASE else JOBS[-1:])
            validate(r)
            print(r['name'],'verified',flush=True)

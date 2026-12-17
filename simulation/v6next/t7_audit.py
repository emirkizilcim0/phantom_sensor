"""Independent diagnostic on the three training rooms with both ray budgets."""
from t7_body import *
def stats(v):
    return np.percentile(np.asarray(v).ravel(),[10,50,90]).tolist()
def main():
    changes=[];levels=[];retained=[];movement=[];static=[];natural=[]
    for m in init()[:3]:
        n=m['name']
        with np.load(BASE/f'field_{n}_r{RAYS}_50_1_0.npz') as f:
            a=f['field'].astype(complex)
        with np.load(BASE/f'{n}_s50_1.npz') as f:
            assert f['rays']==1000000 and f['digest']==m['digest']
            rows=f['rows'].reshape(6,9,2,12,6)
            with np.load(ROOT/m['source']/(n+'.npz')) as z:
                b=np.stack([synth(z,m,j,50,rows[j]) for j in range(6)])
        room(m,rigid=True)
        with np.load(BASE/f'field_{n}_r{RAYS}_50_1_1.npz') as f:
            rigid=f['field']
        rms=lambda x:np.sqrt(np.mean(abs(x)**2,axis=(1,2)))
        changes.extend(rms(a-b)/rms(b))
        levels.extend(abs(20*np.log10(rms(a)/rms(b))))
        movement.extend(rms(a-rigid)/rms(a))
        natural.extend(rms(a-np.roll(a,1,axis=0))/rms(a))
        with np.load(cache(n,50,1)) as q:
            retained.extend(q['keep'])
            static.extend(np.linalg.norm(q['static']-q['static'][0],axis=1)/np.linalg.norm(q['static'][0]))
    result=dict(percentiles=[10,50,90],ray_field_relative_error=stats(changes),ray_level_delta_db=stats(levels),
                gait_change=stats(movement),different_walk_change=stats(natural),retained_path_power=stats(retained),
                background_change=stats(static))
    w.save(BASE/'audit.json',result)
    print(result)
if __name__=='__main__':main()

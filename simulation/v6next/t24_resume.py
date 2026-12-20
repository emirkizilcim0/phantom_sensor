"""Memory-limited runner for the frozen T24 generator. Run as a file on Windows."""
import sys,subprocess
import t24_data as data
from multiprocessing import Pool

def plan_only(split):
    data.Pool=lambda n:Pool(min(n,3),maxtasksperchild=12)
    data.prepare(split)

def render_batches(split):
    data.check()
    rows=data.w.read(data.OUT/(split+'.json'))
    for i in range(0,len(rows),4):
        chunk=rows[i:i+4]
        if all((data.BASE/(r['name']+'_radio.npz')).exists() for r in chunk):
            for r in chunk:data.validate(r)
            continue
        subprocess.run([sys.executable,'-B',__file__,split,str(i)],check=True)

if __name__=='__main__':
    split=sys.argv[1]
    if len(sys.argv)==2:
        if not (data.OUT/('audit_'+split+'.json')).exists():plan_only(split)
        render_batches(split)
    else:
        data.check()
        i=int(sys.argv[2])
        for r in data.w.read(data.OUT/(split+'.json'))[i:i+4]:
            data.g.render(r,jobs=data.g.JOBS[:3])
            data.validate(r)
            print(split,r['name'],'verified',flush=True)

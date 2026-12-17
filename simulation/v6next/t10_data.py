"""Isolate T10 simulation and run unchanged T9 worker in separate processes."""
import sys,subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import t9_data as d
OLD=d.OUT
OUT=OLD.parent/'transfer_10'
BASE=d.BASE.parent/'transfer_10'
d.OUT=OUT
d.BASE=BASE
d.AREA=BASE/'areas'
d.w.sim.AREA_DIR=d.AREA
d.PART={'train':(5201,5300,24),'val':(5301,5400,8),'map':(5401,5700,160),'test':(5801,5900,24)}
def check():
    used=set()
    for root in (OLD,OUT):
        for part in d.PART:
            path=root/(part+'.json')
            if path.is_file():
                for r in d.w.read(path):
                    assert not used.intersection((r['seed'],r['window_hash'],r['digest']))
                    used.update((r['seed'],r['window_hash'],r['digest']))
if __name__=='__main__':
    if sys.argv[1]=='lane':
        for part in sys.argv[3:]:d.radio(part,int(sys.argv[2]),4)
    else:
        for part in sys.argv[2:]:
            d.make(part)
            check()
        if sys.argv[1]=='render':
            def one(i):subprocess.run([sys.executable,'-B',__file__,'lane',str(i),*sys.argv[2:]],check=True)
            with ThreadPoolExecutor(4) as pool:list(pool.map(one,range(4)))

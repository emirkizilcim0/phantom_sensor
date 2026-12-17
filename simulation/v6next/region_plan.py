"""Additional development buildings exclusively for the prospective region comparison."""
from multiprocessing import Pool
import sys
import subprocess
import json
import transfer_plan as P

NAMES=['proc_%02d'%i for i in (26,27,28,29,31,32,33,36)]
assert not set(NAMES).intersection(sum(P.PARTS.values(),[]))
BASE=P.OUT/'region'
STORE=BASE/'paths'


def maps(name):
    import gpub_maps as G
    n=P.META[name]['n_positions']
    assert 16<=n<=32 and not (P.CACHE/f'room_{name}.npz').exists()
    if not (STORE/f'room_{name}.npz').exists():
        G.build(name,dict(n_pos=n,stops=P.STOPS,design='A',part='region'),STORE)
    # Use the frozen clearance and frame checks in this worker's private namespace.
    P.CACHE=STORE
    return P.audit(name,G.GP.load_rooms(),G.GP)


def trace(name):
    import transfer_trace as T
    assert name in NAMES
    T.NEW,T.OUT,T.FRESH=STORE,BASE,NAMES
    # Keep the cumulative parent ledger on every child process.
    main_budget=T.budget
    def bound():
        b=main_budget()
        b.LEDGER=P.OUT/'gpu.jsonl'
        b.HEART=P.OUT/'.pulse.json'
        return b
    T.budget=bound
    T.run(name)


if __name__=='__main__':
    STORE.mkdir(parents=True,exist_ok=True)
    if len(sys.argv)==2:
        trace(sys.argv[1])
    else:
        if not (BASE/'split.json').exists():
            with Pool(3,maxtasksperchild=1) as pool:
                rows=pool.map(maps,NAMES,chunksize=1)
            with (BASE/'split.json').open('x') as f:
                json.dump(dict(rooms=dict(zip(NAMES,rows))),f,indent=2)
        for name in NAMES:
            subprocess.run([sys.executable,'-B','-u',__file__,name],check=True)

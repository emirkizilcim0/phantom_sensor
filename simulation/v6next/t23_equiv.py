"""Phase 0: CUDA vs LLVM (CPU) render equivalence on two dev buildings. Same jobs, same schedule."""
import sys, os, json
import numpy as np
import t23_data as g
name, tag = sys.argv[1], sys.argv[2]
row = [r for r in g.w.read(g.OUT / 'dev.json') if r['name'] == name][0]
if sys.argv[3] == 'render':
    if os.environ.get('KIROSHI_MI_CPU') == '1':
        g.render(row, tag=tag)
    else:
        import t23_ledger as L
        with L.gpu('equivalence probe ' + name, 300):
            g.render(row, tag=tag)
else:
    a = np.load(g.BASE / f'{name}_radio.npz'); b = np.load(g.BASE / f'{name}_{tag}.npz')
    x, y = a['clean'], b['clean']
    rel = np.abs(x - y).max() / np.abs(x).max()
    print(name, 'max rel err', rel, 'mean rel err', (np.abs(x - y).mean() / np.abs(x).mean()))

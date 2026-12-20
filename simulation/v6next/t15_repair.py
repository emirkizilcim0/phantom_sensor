"""Screen candidates separately against the original audit. Never inspect predictions."""
import json,contextlib,io
from unittest.mock import patch
import t15_data as g
from t15_data import d,OUT,BASE

def check(row):
    with patch.object(d.w,'read',return_value=[row]),patch.object(d.w,'save'),contextlib.redirect_stdout(io.StringIO()) as log:
        try:g.prev.audit.audit('test')
        except AssertionError:
            if not log.getvalue():raise
            return log.getvalue()
    return ''

if __name__=='__main__':
    assert not list(BASE.glob('W9_97*_radio.npz'))
    backup=OUT/'initial_test_candidates.json'
    if not backup.exists():backup.write_bytes((OUT/'test.json').read_bytes())
    rows=d.w.read(backup)
    keep=[]
    saved=OUT/'rejections.json'
    rejected=d.w.read(saved) if saved.exists() else {}
    # Run the same per-scan audit on one candidate at a time.
    for i in range(9701,9800):
        if len(keep)==40:break
        existing={r['seed']-619400:r for r in rows}
        if i not in existing and i<=max(existing):continue
        r=existing.get(i) or d.plan(i)
        if not r:continue
        if saved.exists() and i in existing:
            if r['name'] not in rejected:keep.append(r)
            continue
        err=check(r)
        if err:
            rejected[r['name']]=err
            print(r['name'],err,flush=True)
        else:keep.append(r)
    assert len(keep)==40
    if not saved.exists():d.w.save(saved,rejected)
    assert (OUT/'test.json').read_bytes()==backup.read_bytes()
    (OUT/'test.json').write_text(json.dumps(keep,indent=2))
    print('retained',len(keep),'rejected',len(rejected))

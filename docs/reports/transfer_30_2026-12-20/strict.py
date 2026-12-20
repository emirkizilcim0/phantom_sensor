"""Numerical membership amendment. Keep locked code intact, intersect with runtime contains."""
import audit,review
import t30_fit as fit
import t30_eval as ev
import numpy as np
import torch,sys,hashlib
from pathlib import Path
from models.funnel import contains
from functools import wraps

def strict(fn):
    @wraps(fn)
    def checked(ids,fs):
        c,mask=fn(ids,fs)
        before=int(mask.sum())
        for i,a in enumerate(fs):
            f=dict(zip(('direction','width_deg','near','far'),a))
            for j in np.flatnonzero(mask[i]):
                if not contains(f,np.zeros(2),fit.XY[c[i,j]].astype(float)):
                    mask[i,j]=False
        assert mask[:,0].all()
        if before!=int(mask.sum()):print('Rejected edge candidates',before-int(mask.sum()),flush=True)
        # Preserve all original order and padding.
        return c,mask
    return checked

def check():
    assert ev.hashes()==ev.t.w.read(ev.OUT/'lock.json')
    for rec in ev.t.w.read(ev.OUT/'review_lock.json'):
        assert hashlib.sha256(Path(rec['Path']).read_bytes()).hexdigest()==rec['Hash'].lower()
    assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest()==(ev.OUT/'edge.sha256').read_text().strip().lower()
    fit.pool=review.pool=strict(fit.pool)
    review.integer_pool=strict(review.integer_pool)

if __name__=='__main__':
    torch.set_num_threads(3)
    check()
    part=sys.argv[1]
    if part=='val':
        import validate
        validate.test()
    elif part=='dev':
        review.validation()
    else:
        assert part in ('test','matched')
        if not (ev.OUT/(part+'_report.json')).exists():ev.run(part)
        review.fresh(part)

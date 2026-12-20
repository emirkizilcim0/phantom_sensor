"""Development-only checks of conditional controls, candidate handling and tie cases."""
import audit
import numpy as np
import torch
import t30_eval as e

@torch.no_grad()
def test():
    assert e.hashes()==e.t.w.read(e.OUT/'lock.json')
    a=e.tf.load_split('val')
    z={k:torch.cat([r['z']['moving_causal'][k] for r in a]) for k in a[0]['z']['moving_causal']}
    d=e.model(z)
    alt=dict(z)
    for k in ('feat','radio'):alt[k]=z[k][torch.arange(len(z[k]))^1]
    fixed=e.model(alt,d);swapped=e.model(alt)
    assert np.array_equal(fixed['scan'],d['scan'])
    v=e.development('val')
    report=e.assess(d,v['y'],v['ok'],swapped,fixed)
    assert report['T30']==e.t.w.read(e.OUT/'val_report.json')['T30']
    d.update(target=v['y'],ok=v['ok'],fixed_full=fixed['full'])
    check=audit.opportunity(d,None)
    assert check['rescued']==10 and check['introduced']==4
    f=np.array([[np.pi/4,1.,.41,.45]])
    ids=np.array([[300,301,302]])
    c,mask=e.pool(ids,f)
    assert c.shape==(1,1) and mask.all()
    for j in range(3):
        assert set(e.reorder(ids,ids[:,j])[0])==set(ids[0])
    print('Validation parity, fixed control, singleton funnel and exact alternate swaps passed.',check)

if __name__=='__main__':
    torch.set_num_threads(3);test()

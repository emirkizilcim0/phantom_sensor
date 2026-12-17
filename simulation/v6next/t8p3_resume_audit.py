"""CPU replication and descriptive diagnostics. Does not change Phase 3 selection or inference."""
import json
import zlib
import numpy as np
import torch
import t8p3_htx as h

OUT = h.L.OUT

def near_audit():
    torch.set_num_threads(3)
    rows = h.P2.build("walk12")
    assert len(rows)==163
    rooms,folds = h.folds(rows)
    labels = [h.DR.targets(r)[0]['H_near_tx'] for r in rows]
    y = np.array([int(v[0]) for v in labels])
    valid = np.array([v[1] for v in labels])
    tx = np.stack([r["tx"] for r in rows])
    xy = np.stack([r["traj"][-1] for r in rows])
    file = OUT/"replicated_H.npz"
    if not file.exists():
        rays = np.stack([h.DR.map_feats(r["room"], np.random.default_rng(zlib.crc32(
            f"map|{r['room']}|{r['mi']}|0".encode()))) for r in rows]).astype('f')
        ctx = np.c_[rays,np.c_[tx/3,np.linalg.norm(tx,axis=1,keepdims=True)/3].astype("f")]
        arrays = tuple(torch.tensor(a) for a in h.P.mission_arrays(rows))
        pred = h.cls_cv(rows,arrays,y,valid,ctx,"full")
        np.savez(file,pred=pred,rooms=rooms,folds=folds,y=y,valid=valid,tx=tx,xy=xy)
    with np.load(file) as f:
        assert np.array_equal(f["rooms"],rooms) and np.array_equal(f["valid"],valid)
        pred = f["pred"]
    acc = float(h.DR.bal_acc(y[valid],pred[valid],2))
    previous = json.loads((OUT/"shutdown_snapshot/htx_verify.json").read_text())["H_near_tx"]["full"]
    per={}
    for room in np.unique(rooms):
        keep=(rooms==room)&valid
        near,far=keep&(y==1),keep&(y==0)
        per[room]=dict(near=int(sum(near)),far=int(sum(far)),fold=int(folds[rooms==room][0]),
                       balanced=float(h.DR.bal_acc(y[keep],pred[keep],2)) if near.any() and far.any() else None)
    mixed=np.array([v["balanced"] for v in per.values() if v["balanced"] is not None])
    boot=np.random.default_rng(228).choice(mixed,(5000,len(mixed))).mean(1)
    out=dict(n_valid=int(valid.sum()),n_near=int(y[valid].sum()),balanced=acc,
             saved_balanced=previous,mixed_buildings=len(mixed),mixed_mean=float(mixed.mean()),
             mixed_interval=np.percentile(boot,[2.5,97.5]).tolist(),
             recall_near=float(pred[valid&(y==1)].mean()),recall_far=float(1-pred[valid&(y==0)].mean()))
    print(out,flush=True)
    (OUT/"near_audit.json").write_text(json.dumps(dict(out,by_building=per),indent=2))

if __name__=="__main__":near_audit()

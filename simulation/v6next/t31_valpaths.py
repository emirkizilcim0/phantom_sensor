"""Optional CPU-only prep of the existing validation split during train rendering."""
import t31_data as d
if __name__=='__main__':
    rows=d.w.read(d.OUT.parent/'transfer_23/val.json')
    if not (d.OUT/'audit_val.json').exists():
        with d.Pool(2) as pool:pool.map(d.extend,rows)
        d.w.save(d.OUT/'val.json',rows)
        d.w.save(d.OUT/'audit_val.json',dict(buildings=len(rows),walks=len(rows)*8,visible=0,intersections=0))

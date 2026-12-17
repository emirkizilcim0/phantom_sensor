"""Phase-2 follow-up on CPU (GPU budget nearly exhausted): no-person control for the raw-amplitude CNN at 4 s.
    python simulation/v6next/t8p3_phase2_cpu.py -> transfer_08_phase3/phase2_raw400_noperson.json"""
import json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "simulation/v6next")]
import t8p3_phase2 as P  # DEV defaults to cpu without the GPU argument
import t8p2_learn as P2, t8p3_lib as L
import torch
torch.set_num_threads(6)
rows = P2.build("walk12"); arrays = P.mission_arrays(rows)
t0 = time.time(); r = P.run(rows, arrays, "raw", 400, "no_person"); r["seconds"] = time.time() - t0
(L.OUT / "phase2_raw400_noperson.json").write_text(json.dumps(r, indent=1, default=float))
print("raw 400 no_person", round(r["mean"], 3), r["ci"], round(r["seconds"]))

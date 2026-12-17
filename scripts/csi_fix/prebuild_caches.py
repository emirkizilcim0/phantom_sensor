"""Parse every measured 3DO sequence and HALOC file once in the Espressif byte layout (cache files on D:)."""
import os, sys
from concurrent.futures import ProcessPoolExecutor
os.environ["KIROSHI_CSI_LAYOUT"] = "espressif"
sys.path[:0] = [".", "models"]


def one(job):
    os.environ["KIROSHI_CSI_LAYOUT"] = "espressif"
    sys.path[:0] = [".", "models"]
    kind, x = job
    if kind == "3do":
        from models.train_physics_3do import read_sequence
        return x, len(read_sequence(x)[0])
    from models.csi_presence_free import windows_haloc
    windows_haloc([x], stride=10 ** 6)
    return f"HALOC {x}", "ok"


if __name__ == "__main__":
    from models.csi_datasets import find_sequences
    from models.csi_presence_free import DATA_3DO
    jobs = [("haloc", f) for f in "012345"] + [("3do", s) for s in find_sequences(str(DATA_3DO))]
    with ProcessPoolExecutor(3) as ex:
        for name, n in ex.map(one, jobs):
            print(getattr(name, "path", name), n, flush=True)
    print("CACHES_DONE", flush=True)

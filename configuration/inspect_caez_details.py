
import numpy as np

path = (
    r"D:\Capstone Project Datasets\wifi_human_detection_datasets"
    r"\CAEZ_dataset\caez_5g_indoor_full.npz"
)

# Only use allow_pickle=True for a dataset you trust.
with np.load(path, allow_pickle=True) as data:
    print("=== POSITION DATA ===")
    pos = data["pos"]
    print("Shape:", pos.shape)
    print("First 10 positions:\n", pos[:10])
    print("Min coordinates:", np.nanmin(pos, axis=0))
    print("Max coordinates:", np.nanmax(pos, axis=0))
    print("Unique positions:", len(np.unique(pos, axis=0)))

    print("\n=== TIMESTAMPS ===")
    ts = data["timestamps"]
    print("First 10:", ts[:10])
    print("Range:", np.nanmin(ts), "to", np.nanmax(ts))
    print("First timestamp differences:", np.diff(ts[:10]))

    print("\n=== CSI ARRAY ===")
    H = data["H"]
    print("Shape:", H.shape, "dtype:", H.dtype)
    print("Finite values:", np.isfinite(H).all())
    print("Min / max:", np.nanmin(H), np.nanmax(H))
    print("Mean / std:", np.nanmean(H), np.nanstd(H))
    print("First sample, first link, first 12 values:")
    print(H[0, 0, 0, :12])

    print("\n=== BOUNDING BOX ===")
    print(data["bounding_box"])

    print("\n=== ORU POSITION DICTIONARY ===")
    obj = data["oru_pos_dict"].item()
    print("Object type:", type(obj).__name__)

    if isinstance(obj, dict):
        print("Number of entries:", len(obj))
        for i, (key, value) in enumerate(obj.items()):
            if i == 10:
                print("... truncated")
                break
            print(repr(key), "->", repr(value)[:250])
    else:
        print(repr(obj)[:1500])

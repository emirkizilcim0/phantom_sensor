import numpy as np

path = r"D:\Capstone Project Datasets\wifi_human_detection_datasets\CAEZ_dataset\caez_5g_indoor_full.npz"

data = np.load(path, allow_pickle=True)

print("Available arrays:")
for key in data.files:
    arr = data[key]
    print(f"{key}: shape={arr.shape}, dtype={arr.dtype}")

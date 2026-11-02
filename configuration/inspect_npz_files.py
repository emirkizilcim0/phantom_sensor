import numpy as np

path = r"D:\Capstone Project Datasets\wifi_human_detection_datasets\CAEZ_dataset\caez_5g_indoor_full.npz"
path_simulated = r"C:\Users\Emir\Desktop\Capstone Project\project\kiroshi_optics\datasets\lidar_scans\simulated_scans.npz"
path_caez_wifi_indoor_lshape = r"D:\Capstone Project Datasets\wifi_human_detection_datasets\CAEZ_dataset\caez-wifi-indoor-Lshape\caez-wifi-indoor-1\ap_pos.npz"
sionna_synthetic_dataset_path = r"C:\Users\Emir\Desktop\Capstone Project\project\kiroshi_optics\datasets\sionna_results\synthetic_csi_dataset.npz"
area1_path = r"C:\Users\Emir\Desktop\Capstone Project\project\kiroshi_optics\datasets\lidar_scans\area1_scan.npz"

data = np.load(path, allow_pickle=True)
data_simulated = np.load(path_simulated, allow_pickle=True)
data_caez_wifi_indoor_lshape = np.load(path_caez_wifi_indoor_lshape, allow_pickle=True)
data_sionna_synthetic = np.load(sionna_synthetic_dataset_path, allow_pickle=True)

# random_path = r"maps\Area_5.npz"
# random_data = np.load(random_path, allow_pickle=True)

print("Available arrays:")
for key in area1_path.files:
    arr = area1_path[key]
    print(f"{key}: shape={arr.shape}, dtype={arr.dtype}")

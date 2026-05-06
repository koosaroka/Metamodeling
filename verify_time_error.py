import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import os
import glob
import joblib

DATA_DIR = 'TEST_data_joblib_xy'
MODEL_PATH = 'best_weighted_ftle_phys_v4_focal.pth'
SCALER_PATH = 'scalers_baseline.pkl'

class DNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, 256), nn.ReLU(),
            nn.Linear(256, 512), nn.ReLU(),
            nn.Linear(512, 1024), nn.ReLU(),
            nn.Linear(1024, 2004)
        )
    def forward(self, x):
        return self.net(x)

class PendulumXYDataset(Dataset):
    def __init__(self, data_dir):
        self.input_files = sorted(glob.glob(os.path.join(data_dir, 'inputs_batch_*.npy')))
        self.output_files = sorted(glob.glob(os.path.join(data_dir, 'xy_batch_*.npy')))
        self.samples_per_file = [len(np.load(f, mmap_mode='r')) for f in self.input_files]
        self.cumulative_samples = np.cumsum(self.samples_per_file)
        self.num_samples = self.cumulative_samples[-1]
    def __len__(self): return self.num_samples
    def __getitem__(self, idx):
        file_idx = np.searchsorted(self.cumulative_samples, idx, side='right')
        idx_in_file = idx if file_idx == 0 else idx - self.cumulative_samples[file_idx - 1]
        input_raw = np.load(self.input_files[file_idx], mmap_mode='r')[idx_in_file]
        output_raw = np.load(self.output_files[file_idx], mmap_mode='r')[idx_in_file].flatten()
        return torch.from_numpy(input_raw).float(), torch.from_numpy(output_raw).float()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = DNN().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=False))
model.eval()

scalers = joblib.load(SCALER_PATH)
x_scaler, y_scaler = scalers['x'], scalers['y']

dataset = PendulumXYDataset(DATA_DIR)
data_loader = DataLoader(dataset, batch_size=1024, shuffle=False)

errors_all = []
errors_first_half = []
errors_second_half = []

with torch.no_grad():
    for inputs_raw, targets_raw in data_loader:
        inputs_scaled = x_scaler.transform(inputs_raw.numpy())
        inputs_tensor = torch.from_numpy(inputs_scaled).float().to(device)
        
        outputs_scaled = model(inputs_tensor).cpu().numpy()
        outputs_unscaled = y_scaler.inverse_transform(outputs_scaled)
        
        err = (torch.from_numpy(outputs_unscaled) - targets_raw).pow(2)
        
        err_all = err.mean(dim=1).numpy()
        err_first = err[:, :1002].mean(dim=1).numpy()
        err_second = err[:, 1002:].mean(dim=1).numpy()
        
        errors_all.extend(err_all)
        errors_first_half.extend(err_first)
        errors_second_half.extend(err_second)

print(f"--- 10-Second Prediction Model ({MODEL_PATH}) Analysis ---")
print(f"Total Mean Error (0-10s) : {np.mean(errors_all):.6f}")
print(f"First Half Error (0-5s)  : {np.mean(errors_first_half):.6f}")
print(f"Second Half Error (5-10s): {np.mean(errors_second_half):.6f}")

print(f"\nMax Error (0-10s) : {np.max(errors_all):.6f}")
print(f"Max Error (0-5s)  : {np.max(errors_first_half):.6f}")
print(f"Max Error (5-10s) : {np.max(errors_second_half):.6f}")

print(f"\nErrors > 0.1 ratio (0-10s): {np.mean(np.array(errors_all) > 0.1):.4f}")
print(f"Errors > 0.1 ratio (0-5s) : {np.mean(np.array(errors_first_half) > 0.1):.4f}")
print(f"Errors > 0.1 ratio (5-10s): {np.mean(np.array(errors_second_half) > 0.1):.4f}")

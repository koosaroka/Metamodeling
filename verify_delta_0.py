import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import os
import glob
import joblib

DATA_DIR = 'TEST_data_joblib_xy'
MODEL_BASE_PATH = 'best_xy_scaled_baseline.pth'
MODEL_FOCAL_PATH = 'best_weighted_ftle_phys_v4_focal.pth'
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
    def forward(self, x): return self.net(x)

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

# Load scalers
scalers = joblib.load(SCALER_PATH)
x_scaler, y_scaler = scalers['x'], scalers['y']

# Load models
model_base = DNN().to(device)
model_base.load_state_dict(torch.load(MODEL_BASE_PATH, map_location=device, weights_only=False))
model_base.eval()

model_focal = DNN().to(device)
model_focal.load_state_dict(torch.load(MODEL_FOCAL_PATH, map_location=device, weights_only=False))
model_focal.eval()

dataset = PendulumXYDataset(DATA_DIR)
data_loader = DataLoader(dataset, batch_size=2048, shuffle=False)

# We want to measure the average error at specific time intervals: 0~1s, 1~2s, 2~3s, ..., 9~10s
# 10s = 1002 steps -> 1s = 100 steps
step_intervals = [(0, 10), (10, 50), (50, 100), (100, 200)]
interval_names = ['0~0.1s (Initial)', '0.1~0.5s', '0.5~1.0s', '1.0~2.0s']

base_interval_errors = {name: [] for name in interval_names}
focal_interval_errors = {name: [] for name in interval_names}

with torch.no_grad():
    for inputs_raw, targets_raw in data_loader:
        inputs_scaled = x_scaler.transform(inputs_raw.numpy())
        inputs_tensor = torch.from_numpy(inputs_scaled).float().to(device)
        
        # Predictions
        out_base = model_base(inputs_tensor).cpu().numpy()
        out_focal = model_focal(inputs_tensor).cpu().numpy()
        
        # Inverse transform
        pred_base = y_scaler.inverse_transform(out_base).reshape(-1, 1002, 2)
        pred_focal = y_scaler.inverse_transform(out_focal).reshape(-1, 1002, 2)
        target = targets_raw.numpy().reshape(-1, 1002, 2)
        
        # Calculate MSE per step for this batch
        err_base = np.mean((pred_base - target)**2, axis=2) # Shape: (batch, 1002)
        err_focal = np.mean((pred_focal - target)**2, axis=2)
        
        for name, (start, end) in zip(interval_names, step_intervals):
            base_interval_errors[name].extend(np.mean(err_base[:, start:end], axis=1))
            focal_interval_errors[name].extend(np.mean(err_focal[:, start:end], axis=1))

print("=== Comparison of Initial Prediction Errors (Delta_0) ===")
for name in interval_names:
    b_err = np.mean(base_interval_errors[name])
    f_err = np.mean(focal_interval_errors[name])
    diff_pct = (f_err - b_err) / b_err * 100
    print(f"Time {name:<17}: Base Error = {b_err:.6f}, Focal Error = {f_err:.6f} ({diff_pct:+.2f}%)")


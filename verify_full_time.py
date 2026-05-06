import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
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
scalers = joblib.load(SCALER_PATH)
x_scaler, y_scaler = scalers['x'], scalers['y']

model_base = DNN().to(device)
model_base.load_state_dict(torch.load(MODEL_BASE_PATH, map_location=device, weights_only=False))
model_base.eval()

model_focal = DNN().to(device)
model_focal.load_state_dict(torch.load(MODEL_FOCAL_PATH, map_location=device, weights_only=False))
model_focal.eval()

dataset = PendulumXYDataset(DATA_DIR)
data_loader = DataLoader(dataset, batch_size=2048, shuffle=False)

# Compare the whole spectrum
step_intervals = [(0, 100), (100, 300), (300, 500), (500, 700), (700, 1002)]
interval_names = ['0~1s', '1~3s', '3~5s', '5~7s', '7~10s']

base_interval_errors = {name: [] for name in interval_names}
focal_interval_errors = {name: [] for name in interval_names}
base_max_errors = {name: [] for name in interval_names}
focal_max_errors = {name: [] for name in interval_names}

with torch.no_grad():
    for inputs_raw, targets_raw in data_loader:
        inputs_scaled = x_scaler.transform(inputs_raw.numpy())
        inputs_tensor = torch.from_numpy(inputs_scaled).float().to(device)
        
        out_base = model_base(inputs_tensor).cpu().numpy()
        out_focal = model_focal(inputs_tensor).cpu().numpy()
        
        pred_base = y_scaler.inverse_transform(out_base).reshape(-1, 1002, 2)
        pred_focal = y_scaler.inverse_transform(out_focal).reshape(-1, 1002, 2)
        target = targets_raw.numpy().reshape(-1, 1002, 2)
        
        err_base = np.mean((pred_base - target)**2, axis=2)
        err_focal = np.mean((pred_focal - target)**2, axis=2)
        
        for name, (start, end) in zip(interval_names, step_intervals):
            base_interval_errors[name].extend(np.mean(err_base[:, start:end], axis=1))
            focal_interval_errors[name].extend(np.mean(err_focal[:, start:end], axis=1))
            base_max_errors[name].extend(np.max(err_base[:, start:end], axis=1))
            focal_max_errors[name].extend(np.max(err_focal[:, start:end], axis=1))

print("=== Prediction Errors over Time ===")
for name in interval_names:
    b_mean = np.mean(base_interval_errors[name])
    f_mean = np.mean(focal_interval_errors[name])
    b_max = np.max(base_max_errors[name])
    f_max = np.max(focal_max_errors[name])
    
    print(f"[{name}]")
    print(f"  Mean - Base: {b_mean:.6f} | Focal: {f_mean:.6f} ({((f_mean-b_mean)/b_mean)*100:+.1f}%)")
    print(f"  Max  - Base: {b_max:.6f} | Focal: {f_max:.6f}")

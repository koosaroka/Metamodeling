import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import os
import glob
import joblib
import scipy.stats as stats

DATA_DIR = 'TEST_data_joblib_xy'
MODEL_PATH = 'best_weighted_ftle_phys_v4_focal.pth'
SCALER_PATH = 'scalers_baseline.pkl'
FTLE_CSV = 'Test_errors_with_FTLE.csv'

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
model = DNN().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=False))
model.eval()

scalers = joblib.load(SCALER_PATH)
x_scaler, y_scaler = scalers['x'], scalers['y']

dataset = PendulumXYDataset(DATA_DIR)
data_loader = DataLoader(dataset, batch_size=1024, shuffle=False)

df_ftle = pd.read_csv(FTLE_CSV)
ftle_values = df_ftle['ftle'].values

# Track "divergence time" = the first time step where instantaneous error > 0.1
# Max 1002
divergence_steps = []
max_errors_per_step = []

with torch.no_grad():
    for inputs_raw, targets_raw in data_loader:
        inputs_scaled = x_scaler.transform(inputs_raw.numpy())
        inputs_tensor = torch.from_numpy(inputs_scaled).float().to(device)
        outputs_scaled = model(inputs_tensor).cpu().numpy()
        outputs_unscaled = y_scaler.inverse_transform(outputs_scaled)
        
        # Calculate Squared Error per time step (shape: Batch x 1002)
        # 2004 targets = [x1, y1, x2, y2, ...]
        pred_xy = outputs_unscaled.reshape(-1, 1002, 2)
        target_xy = targets_raw.numpy().reshape(-1, 1002, 2)
        
        # Euclidean distance error per step
        err_step = np.sqrt(np.sum((pred_xy - target_xy)**2, axis=2))
        
        # Find first step where err > 0.1
        threshold = 0.1
        # If never exceeds, divergence time = 1002
        exceeds = err_step > threshold
        first_exceed = np.argmax(exceeds, axis=1)
        # argmax returns 0 if all are False
        first_exceed[~exceeds.any(axis=1)] = 1002
        
        divergence_steps.extend(first_exceed)

divergence_steps = np.array(divergence_steps)

# Calculate Correlation
corr_p, _ = stats.pearsonr(ftle_values, divergence_steps)
corr_s, _ = stats.spearmanr(ftle_values, divergence_steps)

print("=== FTLE vs Divergence Time (Step when Error > 0.1) ===")
print(f"Pearson Correlation : {corr_p:.4f}")
print(f"Spearman Correlation: {corr_s:.4f}")

df_div = pd.DataFrame({'ftle': ftle_values, 'div_step': divergence_steps})
df_div['ftle_decile'] = pd.qcut(df_div['ftle'], 10, labels=False)

summary = df_div.groupby('ftle_decile').agg({
    'ftle': 'mean',
    'div_step': 'mean'
}).round(4)

print("\n--- Average Divergence Step by FTLE Decile (Higher is Better/Later) ---")
print(summary)

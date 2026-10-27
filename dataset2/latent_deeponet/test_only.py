"""
test_only.py — loads saved weights and computes test_sample_mse.npy
Run after train.py has completed and saved results_deeponet/deeponet_p_1024.npy
"""
import os, time
import numpy as np
import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# import model definitions from train.py
from train import (
    prepare_data, create_deeponet_model, create_train_state
)

# ── paths ─────────────────────────────────────────────────────────────────────
_data_dir = '../../data/dataset2'
_enc_dir  = '.'

train_paths = [os.path.join(_data_dir, f'train_case{i}.npz') for i in range(1, 5)]
test_paths  = [os.path.join(_data_dir, f'test_case{i}.npz')  for i in range(1, 5)]

weights_path = './results_deeponet/deeponet_p_1024.npy'
p = 1024

# ── load data ─────────────────────────────────────────────────────────────────
print("Loading data...")
train_data, test_data = prepare_data(*train_paths, *test_paths,
                                     num_train=3600, num_test=400)
branch_test, trunk_inputs, phase_test = test_data
print(f"  branch_test: {branch_test.shape}, phase_test: {phase_test.shape}")

# ── rebuild model and load weights ────────────────────────────────────────────
print("Loading model weights...")
key   = jax.random.PRNGKey(0)
model = create_deeponet_model(key, p=p)
state = create_train_state(model, key, learning_rate=1e-3)

saved = np.load(weights_path, allow_pickle=True).item()
import flax
state = state.replace(params=saved['params'])
print("  Weights loaded.")

# ── inference ─────────────────────────────────────────────────────────────────
print("Running inference on 400 test samples...")
t0 = time.time()
predictions = state.apply_fn(
    {'params': state.params}, branch_test, trunk_inputs,
    train=False, rngs={'dropout': jax.random.PRNGKey(0)}
)
t1 = time.time()
print(f"  Inference time: {t1 - t0:.4f} s  ({(t1-t0)/400*1000:.2f} ms/sample)")
print(f"  predictions shape: {predictions.shape}")

# ── per-sample MSE ────────────────────────────────────────────────────────────
sample_mse = jnp.mean((predictions - phase_test) ** 2,
                       axis=tuple(range(1, predictions.ndim)))
sample_mse_np = np.array(sample_mse)
np.save('test_sample_mse.npy', sample_mse_np)
print(f"  Mean test MSE = {sample_mse_np.mean():.4e}")
print(f"  Saved → test_sample_mse.npy")

# ── plot ──────────────────────────────────────────────────────────────────────
os.makedirs('plots_deeponet', exist_ok=True)
mean_mse = float(sample_mse_np.mean())
plt.figure(figsize=(6, 4))
plt.plot(sample_mse_np, 'o', markersize=4, alpha=0.7,
         markerfacecolor='green', markeredgecolor='black')
plt.axhline(mean_mse, color='red', linestyle='--', linewidth=2,
            label=f'Mean MSE = {mean_mse:.1e}')
plt.xlabel('sample index', fontsize=12)
plt.ylabel('MSE', fontsize=12)
plt.yscale('log')
plt.grid(True, alpha=0.3)
plt.title('Latent-DeepONet — Test MSE per Sample (Dataset 2)', fontsize=13)
plt.legend()
plt.tight_layout()
plt.savefig('plots_deeponet/test_sample_mse.png', dpi=300)
plt.savefig('plots_deeponet/test_sample_mse.pdf')
print("  Saved → plots_deeponet/test_sample_mse.png/.pdf")

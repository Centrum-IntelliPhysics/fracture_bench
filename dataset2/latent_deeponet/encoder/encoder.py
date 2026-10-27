import os
import sys
import time
import math
import pickle
import warnings
import argparse

import numpy as np
import jax
import jax.numpy as jnp
from jax import random
import jax.nn as jnn
import flax.linen as nn
import optax

import matplotlib
import matplotlib.pyplot as plt
from termcolor import colored
from scipy.io import loadmat

# If DenseNet lives in ../networks.py
sys.path.append("..")
from networks import DenseNet  # expects a constructor: DenseNet(layersizes=[...], activation=...)

# ----------------------------
# Matplotlib / logging hygiene
# ----------------------------
warnings.filterwarnings("ignore")
plt.rcParams.update({'font.size': 9})

# ----------------------------
# Flags and output dirs
# ----------------------------
cluster = False
save = True

if cluster:
    parser = argparse.ArgumentParser()
    parser.add_argument('-seed', dest='seed', type=int, default=0, help='Seed number.')
    args = parser.parse_args()
    seed = args.seed
else:
    seed = 0

print('seed =', seed)
key = random.PRNGKey(seed)
np.random.seed(seed)

# Base results directory
base_resultdir = os.path.join(os.getcwd(), 'Latent-operator_results', f'seed={seed}', 'Autoencoder_MLP')
os.makedirs(base_resultdir, exist_ok=True)

# Optional redirect of stdout on cluster
if save and cluster:
    orig_stdout = sys.stdout
    q = open(os.path.join(base_resultdir, f'output-seed={seed}.txt'), 'w')
    sys.stdout = q
    print("------START------")

# ----------------------------
# Load data
# ----------------------------

def last_phase_f(file_path):
    data = np.load(file_path)
    phase_field = data['phase_field']  # expect shape (N, T, H, W, 1)
    # Use final timestep (T-1) and squeeze the last channel
    phase_field = phase_field[:, -1, :, :, 0]  # shape (N, H, W)
    del data
    return phase_field


file_path1 = "../../../data/dataset2/train_case1.npz"  
file_path2 = "../../../data/dataset2/train_case2.npz"  
file_path3 = "../../../data/dataset2/train_case3.npz"  
file_path4 = "../../../data/dataset2/train_case4.npz" 

paths = [file_path1, file_path2, file_path3, file_path4]
train_phase_field = np.concatenate([last_phase_f(p) for p in paths], axis=0)

test_path1 = "../../../data/dataset2/test_case1.npz"  
test_path2 = "../../../data/dataset2/test_case2.npz"  
test_path3 = "../../../data/dataset2/test_case3.npz" 
test_path4 = "../../../data/dataset2/test_case4.npz" 

paths = [test_path1, test_path2, test_path3, test_path4]
test_phase_field = np.concatenate([last_phase_f(p) for p in paths], axis=0)


data = np.load(file_path1)
grid_x = np.array(data['grid_x'])  # shape (H, W)
grid_y = np.array(data['grid_y'])  # shape (H, W)
H, W = grid_x.shape
nx1, nx2 = H, W


outputs_train = jnp.array(train_phase_field)  
outputs_test  = jnp.array(test_phase_field)   

# Sanity prints
print("grid_x.shape, grid_y.shape:", grid_x.shape, grid_y.shape)  # (H, W)
print("outputs_train.shape:", outputs_train.shape)
print("outputs_test.shape:", outputs_test.shape)
print("#" * 80)

# ---------------------------------------
# Model: simple MLP Autoencoder container
# ---------------------------------------
class Autoencoder_MLP(nn.Module):
    encoder_net: nn.Module
    decoder_net: nn.Module

    @nn.compact
    def __call__(self, x):  # x: (B, H*W)
        z = self.encoder_net(x)
        return self.decoder_net(z)

    # Expose helpers for encode/decode
    def encode(self, x):
        return self.encoder_net(x)

    def decode(self, z):
        return self.decoder_net(z)

# ---------------------------------------
# Loss, optimizer, training utilities
# ---------------------------------------
def loss_fn(params, data_batch, model):
    # data_batch: (B, H*W)
    recon = model.apply(params, data_batch)
    return jnp.mean((recon - data_batch) ** 2)

value_and_grad = jax.value_and_grad(loss_fn)

def train_autoencoder(model, outputs_train, latent_dim, key, n_epochs=10, resultdir_=None):
    """
    outputs_train: (N, H, W) — we will flatten to (N, H*W) batch-wise consistently
    """
    print(colored(f'LATENT DIMENSION = {latent_dim}', 'red'))
    print("------STARTED-TRAINING------")
    t0 = time.time()

    bs = 128
    scheduler = optax.exponential_decay(init_value=1e-3, transition_steps=1000, decay_rate=0.9)
    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.scale_by_adam(),
        optax.scale_by_schedule(scheduler),
        optax.scale(-1.0),
    )

    input_dim = nx1 * nx2
    dummy_input = jnp.ones((1, input_dim))
    params = model.init(key, dummy_input)
    opt_state = tx.init(params)

    epoch_losses = []
    best_loss = float('inf')
    best_params = params

    if resultdir_ is not None:
        os.makedirs(resultdir_, exist_ok=True)

    N = outputs_train.shape[0]

    for epoch in range(n_epochs):
        # Shuffle
        key, subkey = random.split(key)
        perm = random.permutation(subkey, N)
        train_shuf = outputs_train[perm]  # (N, H, W)

        # Make batches (include leftover)
        n_full = N // bs
        batches = []
        for i in range(n_full):
            batches.append(train_shuf[i*bs:(i+1)*bs])
        if N % bs != 0:
            batches.append(train_shuf[n_full*bs:])

        running = 0.0  # python float

        for batch in batches:
            # Flatten (B, H*W) in C-order consistent with file
            data_batch = batch.reshape(-1, input_dim)

            loss_val, grads = value_and_grad(params, data_batch, model)
            updates, opt_state = tx.update(grads, opt_state, params)
            params = optax.apply_updates(params, updates)

            running += float(loss_val)

        avg_epoch_loss = running / len(batches)
        epoch_losses.append(avg_epoch_loss)

        if avg_epoch_loss < best_loss:
            best_loss = avg_epoch_loss
            best_params = params

        if epoch % 100 == 0:
            print(f"Epoch {epoch:4d} — avg loss = {avg_epoch_loss:.4e}")

    print("------ENDED-TRAINING------")
    print("Time (sec):", time.time() - t0)

    if resultdir_ is not None:
        plt.figure()
        plt.plot(range(n_epochs), epoch_losses, label='epoch train loss')
        plt.yscale('log')
        plt.xlabel('Epoch')
        plt.ylabel('Average Training Loss')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(resultdir_, 'epoch_loss_plot.pdf'))
        plt.close()

    return model, best_params, key

# ---------------------------------------
# Plotting utilities: use grid_x, grid_y
# ---------------------------------------
def plot_recon_pair(i, phi_true_hw, phi_recon_hw, grid_x, grid_y, resultdir_):
    """
    phi_true_hw, phi_recon_hw: (H, W)
    """
    vmin, vmax = 0.0, 1.0
    fig, axs = plt.subplots(1, 3, figsize=(12, 3))

    cs1 = axs[0].pcolormesh(grid_x, grid_y, phi_true_hw, shading='auto', cmap='seismic', vmin=vmin, vmax=vmax)
    axs[0].set_title(f'Ground Truth, Sample {i+1}')
    fig.colorbar(cs1, ax=axs[0])

    cs2 = axs[1].pcolormesh(grid_x, grid_y, phi_recon_hw, shading='auto', cmap='seismic', vmin=vmin, vmax=vmax)
    axs[1].set_title(f'Prediction, Sample {i+1}')
    fig.colorbar(cs2, ax=axs[1])

    abs_err = np.abs(phi_true_hw - phi_recon_hw)
    cs3 = axs[2].pcolormesh(grid_x, grid_y, abs_err, shading='auto', cmap='Oranges')
    axs[2].set_title(f'Abs Error, Sample {i+1}')
    fig.colorbar(cs3, ax=axs[2])

    for ax in axs:
        ax.set_aspect('equal')
        ax.set_xlabel('x')
        ax.set_ylabel('y')

    plt.tight_layout()
    os.makedirs(resultdir_, exist_ok=True)
    fig.savefig(os.path.join(resultdir_, f'Test-AE_{i+1}.pdf'))
    plt.close(fig)

# ---------------------------------------
# Train / evaluate over latent dims
# ---------------------------------------
latent_dims = [256*4]  

best_model = None
best_params_global = None
best_latent_dim = None
best_loss_global = float('inf')

for latent_dim in latent_dims:
    print(f"TRAINING AUTOENCODER WITH LATENT DIMENSION: {latent_dim}")

    input_dim = nx1 * nx2
    encoder_net = DenseNet(layersizes=[input_dim, 1024, 256, 256, latent_dim], activation=jnn.leaky_relu)
    decoder_net = DenseNet(layersizes=[latent_dim, 256, 256, 1024, input_dim], activation=jnn.leaky_relu)
    model = Autoencoder_MLP(encoder_net=encoder_net, decoder_net=decoder_net)

    # Train
    resultdir_ = os.path.join(base_resultdir, f'latent_{latent_dim}')
    trained_model, params, key = train_autoencoder(
        model, outputs_train, latent_dim, key, n_epochs=int(1e4), resultdir_=resultdir_  # adjust epochs as needed
    )

    # Evaluate on test set
    data_test = outputs_test.reshape(-1, input_dim)  # (100, H*W)
    recon_test = trained_model.apply(params, data_test)  # (100, H*W)
    test_loss = jnp.mean((recon_test - data_test) ** 2)
    test_loss_val = float(test_loss)

    print("data_test.shape:", data_test.shape)
    print("recon_test.shape:", recon_test.shape)
    print(f"TEST DATA RECONSTRUCTION ERROR (latent={latent_dim}): {test_loss_val:.4e}")
    print('*' * 80)

    # Track global best
    if test_loss_val < best_loss_global:
        best_loss_global = test_loss_val
        best_model = trained_model
        best_params_global = params
        best_latent_dim = latent_dim

# ---------------------------------------
# Encode train/test with the best model
# ---------------------------------------
assert best_model is not None, "Training failed to produce a model."

input_dim = nx1 * nx2

# Train encodings
encoded_train = np.zeros((outputs_train.shape[0], best_latent_dim, 1), dtype=np.float32)
for i in range(outputs_train.shape[0]):
    x_i = outputs_train[i].reshape(1, input_dim)
    z_i = best_model.apply(best_params_global, x_i, method=best_model.encode)
    encoded_train[i] = np.array(z_i).T.reshape(best_latent_dim, 1)
np.save(os.path.join(base_resultdir, "encoded_train.npy"), encoded_train)

# Test encodings
encoded_test = np.zeros((outputs_test.shape[0], best_latent_dim, 1), dtype=np.float32)
t0 = time.time()
for i in range(outputs_test.shape[0]):
    x_i = outputs_test[i].reshape(1, input_dim)
    z_i = best_model.apply(best_params_global, x_i, method=best_model.encode)
    encoded_test[i] = np.array(z_i).T.reshape(best_latent_dim, 1)
infer_time = time.time() - t0
print(f"time for inference for {outputs_test.shape[0]} samples is: {infer_time:.4f} s")
np.save(os.path.join(base_resultdir, "encoded_test.npy"), encoded_test)

# ---------------------------------------
# Make sanity plots for a few samples
# ---------------------------------------
plot_dir = os.path.join(base_resultdir, f'latent_{best_latent_dim}', 'plots')
os.makedirs(plot_dir, exist_ok=True)

# Reconstruct entire test set once for plotting
data_test = outputs_test.reshape(-1, input_dim)  # (100, H*W)
recon_test = best_model.apply(best_params_global, data_test)  # (100, H*W)
recon_test_np = np.array(recon_test)  # to numpy

for i in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]:  # pick any indices in [0, test_size-1]
    phi_true_hw = np.array(outputs_test[i]).reshape(nx1, nx2)          # (H, W)
    phi_recon_hw = recon_test_np[i].reshape(nx1, nx2)                   # (H, W)
    plot_recon_pair(i, phi_true_hw, phi_recon_hw, grid_x, grid_y, plot_dir)

# ---------------------------------------
# Final save + report
# ---------------------------------------
print(f"BEST LATENT DIMENSION: {best_latent_dim}, TEST RECONSTRUCTION ERROR: {best_loss_global:.3e}")

# Save params of best model
with open(os.path.join(base_resultdir, f'best-pretrained-autoencoder-MLP_params_latent={best_latent_dim}.pkl'), 'wb') as f:
    pickle.dump(best_params_global, f)

if save and cluster:
    print("------END------")
    sys.stdout = orig_stdout
    q.close()

import jax
import jax.numpy as jnp
from jax import random, jit, grad, vmap
from flax import linen as nn
import numpy as np
import scipy.io
from functools import partial
import optax
from typing import Sequence, Tuple, Optional, NamedTuple
from functools import reduce
import time
from datetime import datetime
import os
import matplotlib.pyplot as plt
import logging
from datetime import datetime
import equinox as eqx
from matplotlib.patches import Circle
from jax import tree_util
import math


from matplotlib import font_manager
import matplotlib.pyplot as plt

# suppose you see “Times New Roman.ttf” in that list:
font_path = 'times.ttf'  # optional Times New Roman file; matplotlib default is used if absent
if os.path.exists(font_path):
    font_manager.fontManager.addfont(font_path)

# now set it as your serif font
plt.rcParams['font.family']    = 'serif'
plt.rcParams['font.serif']     = ['Times New Roman']
plt.rcParams['mathtext.fontset']= 'stix'




import numpy as np
import matplotlib.pyplot as plt
import os

def plot_mse_per_sample(predictions, targets, title="MSE per Sample", save_dir=None, filename="mse_per_sample.png"):
    """
    Compute and plot mean-squared-error for each sample in the batch.

    Args:
      predictions: array‑like of shape (B, ...), your model outputs
      targets:     array‑like of shape (B, ...), the ground truth
      title:       plot title
      save_dir:    if not None, will mkdir and save plot there
      filename:    name of the file to save in save_dir

    Returns:
      mses:        numpy array of shape (B,) with MSE for each sample
    """
    # to numpy (works if inputs are jax arrays or numpy arrays)
    pred = np.asarray(predictions)
    tgt  = np.asarray(targets)

    # compute per-sample MSE: average over all dims except the batch axis
    axes = tuple(range(1, pred.ndim))
    mses = np.mean((pred - tgt)**2, axis=axes)

    # make the plot
    plt.figure(figsize=(6,4))
    plt.plot(mses, 'o', markersize=5, alpha=0.7)
    plt.xlabel("Sample index", fontsize=12, fontweight='bold')
    plt.ylabel("MSE",          fontsize=12, fontweight='bold')
    plt.title(title,          fontsize=14, fontweight='bold')
    plt.yscale('log')
    plt.grid(True, alpha=0.3)

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        outpath = os.path.join(save_dir, filename)
        plt.savefig(outpath, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {outpath}")

    plt.show()
    plt.close()

    return mses



n_blocks = 3

def setup_logging():
    if not os.path.exists('plots'):
        os.makedirs('plots')

    logging.basicConfig(
        filename='logs.txt',
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s' )
    

def save_loss_plot(train_losses, test_losses, width, file_name):
    mse_data = {'train_mse': train_losses, 'test_mse': test_losses, 'epochs': len(train_losses)}
    np.save(f'mse_data.npy', mse_data)
    
    outdir = "plots_fno"
    os.makedirs(outdir, exist_ok=True)

    plt.figure(figsize=(6, 4))
    plt.plot(train_losses, color='blue', linewidth=1, label='Training Loss')
    plt.plot(test_losses, color='red', linewidth=1, label='Test Loss')
    plt.xlabel('Epoch', fontsize=12, fontweight='bold')
    plt.ylabel('Loss', fontsize=12, fontweight='bold')
    plt.yscale('log')
    plt.legend()
    plt.grid(True, alpha=0.5)
    plt.title(f'FNO Loss vs Epoch (width={width})', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{outdir}/{file_name}.png", dpi=300, bbox_inches='tight')
    plt.close()   
    

@partial(jit, static_argnums=(1, 2))
def train_step(state, model, tx, batch):
    """Performs a single training step"""
    x, y = batch
    
    def loss_fn(params):
        
        pred = model.apply({'params': params}, x)
        weights = 1.0 + 5 * (y > 0.5)
        error = jnp.mean(weights * jnp.abs(pred - y)) #data2 L1_error
        mse = jnp.mean((pred - y)**2)
        return error, mse
        
        

    (loss, mse), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
    
    updates, opt_state = tx.update(grads, state.opt_state, params=state.params)
    params = optax.apply_updates(state.params, updates)
    
    new_rng = random.fold_in(state.rng, state.step)
    
    return state._replace( params=params, opt_state=opt_state, step=state.step + 1, rng=new_rng), loss, mse

            
def plot_test_results(state, model, x_test, y_test, num_samples=5):
    sample_idx = [80, 149, 257, 355,\
    46, 112, 220, 318]                            #sample ID
    
    
    sample_idx = jnp.array(sample_idx, dtype=jnp.int32) - 1     #PYTHON indexing

    sample_idx = jnp.array(sample_idx)

    x_sample = x_test[sample_idx]
    y_sample = y_test[sample_idx]

    #del x_test, y_test

    start_time = time.time()

    rngs = {f'spectral_{i}': random.fold_in(state.rng, i) for i in range(n_blocks)}
    predictions = model.apply({'params': state.params}, x_sample)

    end_time = time.time()
    infer_time = end_time - start_time

    print(f'Inference time for {len(sample_idx)} samples: {infer_time:.4f} seconds')

    y_sample_decoded_un = y_sample # y_normalizer.decode(y_sample)
    predictions_decoded_un = predictions #y_normalizer.decode(predictions)
    y_sample_decoded = y_sample_decoded_un 
    #del x_sample, y_sample, predictions, y_sample_decoded_un

    predictions_decoded = predictions_decoded_un
    #del predictions_decoded_un
    outdir = "plots_fno"
    os.makedirs(outdir, exist_ok=True)

    f = 43
    channels = slice(0, 2)

    # Plot results for each sample
    for idx_in_batch, orig_idx in enumerate(sample_idx):
        
        # Calculate magnitude of vectors (phase field)
        true_mag = np.sqrt(np.sum(y_sample_decoded[idx_in_batch, :, :, channels]**2, axis=-1))
        pred_mag = np.sqrt(np.sum(predictions_decoded[idx_in_batch, :, :, channels]**2, axis=-1))
        error = np.abs(true_mag - pred_mag)
        
        
        print('max_error is for sample 1 is: ', error.max())
        
        imgs = [true_mag.T, pred_mag.T, error.T]
        # Set common color scale
        vmin, vmax = 0 , 1
        titles = ["True","Prediction", "Abs Error" ]

        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        plt.subplots_adjust(wspace=0.1, bottom=0.1)
        # --- Panel 0: true 20g, own colorbar ---
        im0 = axes[0].imshow(
        imgs[0], cmap="seismic", extent=[0, 1, 0, 2],
        origin="lower", vmin=0, vmax=1
            )

        axes[0].axis("off")
        axes[0].set_title(titles[0], fontsize=28)
        cbar0 = fig.colorbar(
            im0, ax=axes[0], orientation="vertical",
            fraction=0.1, pad=0.01
        )
   
        im1 = axes[1].imshow(
            imgs[1], cmap="seismic", extent=[0, 1, 0, 2],
            origin="lower", vmin=0, vmax=1
        )
        axes[1].set_title(titles[1], fontsize=20)
        axes[1].axis("off")
        cbar_err = fig.colorbar(
            im1, ax=axes[1],
            orientation="vertical",
            fraction=0.1, pad=0.01
        )

        im2 = axes[2].imshow(
            imgs[2], cmap="Oranges", extent=[0, 1, 0, 2],
            origin="lower", vmin=0, vmax = 0.5
        )
        axes[2].set_title(titles[2], fontsize=20)
        axes[2].axis("off")
        cbar2 = fig.colorbar(
            im2, ax=axes[2], orientation="vertical",
            fraction=0.1, pad=0.01
        )

        # *** NEW: annotate max abs error ***
        max_err = error.max()
        axes[2].text(
            0.5, -0.08,
            f"max |error| = {max_err:.2f}",
            transform=axes[2].transAxes,
            ha='center', va='top',
            fontsize=14
        )


        filename = f"DON_PF_sample{orig_idx+1}_fr_{f}.jpg"
        filepath = os.path.join(outdir, filename)
        plt.savefig(filepath, dpi=300)
        plt.show()


class RangeNormalizer:
    def __init__(self, x, low=-1.0, high=1.0):
        mymin = jnp.min(jnp.min(x, axis=0).reshape(-1))
        mymax = jnp.max(jnp.max(x, axis=0).reshape(-1))
        self.a = (high - low)/(mymax - mymin)
        self.b = -self.a*mymax + high

    def encode(self, x):
        s = x.shape
        x = x.reshape(s[0], -1)
        x = self.a*x + self.b
        return x.reshape(s)

    def decode(self, x):
        s = x.shape
        x = x.reshape(s[0], -1)
        x = (x - self.b)/self.a
        return x.reshape(s)


class SpectralConv2d(nn.Module):
    in_ch: int; out_ch: int; modes1: int; modes2: int

    @nn.compact
    def __call__(self, x):  # x: (B, C, H, W)
        wr = self.param('wr', nn.initializers.lecun_normal(),
                        (self.in_ch, self.out_ch, self.modes1, self.modes2))
        wi = self.param('wi', nn.initializers.lecun_normal(),
                        (self.in_ch, self.out_ch, self.modes1, self.modes2))
        W = wr + 1j * wi

        x_ft = jnp.fft.rfft2(x)  # (B, C, H, W//2+1)
        # take low modes in both axes jointly, e.g. x_ft[:, :, :m1, :m2]
        out_ft = jnp.zeros_like(x_ft)
        sl = (slice(None), slice(None), slice(0, self.modes1), slice(0, self.modes2))
        # einsum over 2D modes: (B, inC, m1, m2) x (inC, outC, m1, m2) -> (B, outC, m1, m2)
        out_ft = out_ft.at[sl].set(jnp.einsum('bcij,coij->boij', x_ft[sl], W))
        x = jnp.fft.irfft2(out_ft, s=x.shape[-2:])
        return x



class SimpleConv2d(nn.Module):
    """Simple 2D convolution that maintains input dimensions"""
    out_channels: int

    @nn.compact
    def __call__(self, x):
        kernel_init = nn.initializers.lecun_normal()
        kernel_shape = (1, 1, x.shape[1], self.out_channels)
        kernel = self.param('kernel', kernel_init, kernel_shape)
        y = jax.lax.conv_general_dilated(
            x,
            kernel,
            window_strides=(1, 1),
            padding='SAME',
            dimension_numbers=('NCHW', 'HWIO', 'NCHW'))
        return y


class TrainingState(NamedTuple):
    """Container for training state"""
    params: dict
    opt_state: optax.OptState
    rng: jnp.ndarray
    step: int

@partial(jit, static_argnums=(1,))
def eval_step(state, model, batch):
    """Performs a single evaluation step"""
    x, y = batch
    
    pred = model.apply({'params': state.params}, x)
    weights = 1.0 + 5 * (y > 0.5)
    loss = jnp.mean(weights * jnp.abs(pred - y)) #data2 L1_error
    mse_loss = jnp.mean((pred - y)**2)
    
    return loss, mse_loss
    

def dataloader(key, dataset_x, dataset_y, batch_size):
    """Creates a data loader that yields shuffled batches"""
    n_samples = dataset_x.shape[0]
    n_batches = int(jnp.ceil(n_samples / batch_size))
    permutation = jax.random.permutation(key, n_samples)
    
    for batch_id in range(n_batches):
        start = batch_id * batch_size
        end = min((batch_id + 1) * batch_size, n_samples)
        batch_indices = permutation[start:end]
        yield dataset_x[batch_indices], dataset_y[batch_indices]

def train_epoch(state, model, train_ds, batch_size, tx, key):
    """Train for a single epoch using the new dataloader"""
    batch_losses = []
    batch_mse = []
    x_train, y_train = train_ds
    
    # Create new key for dataloader
    key, subkey = random.split(key)
    
    for batch in dataloader(subkey, x_train, y_train, batch_size):
        state, loss, mse = train_step(state, model, tx, batch)
        batch_losses.append(loss)
        batch_mse.append(mse)
    
    return state, jnp.mean(jnp.array(batch_losses)), jnp.mean(jnp.array(batch_mse))

def evaluate(state, model, test_ds, batch_size):
    """Evaluate the model using the new dataloader"""
    batch_losses = []
    batch_mse = []
    x_test, y_test = test_ds
    
    # For evaluation, we don't need to shuffle, but we'll use the same dataloader
    # with a fixed key for consistency
    eval_key = random.PRNGKey(0)
    
    for batch in dataloader(eval_key, x_test, y_test, batch_size):
        loss, mse_loss = eval_step(state, model, batch)
        batch_losses.append(loss)
        batch_mse.append(mse_loss)
    
    return jnp.mean(jnp.array(batch_losses)), jnp.mean(jnp.array(batch_mse))


class FNO2d(nn.Module):
    """Fourier Neural Operator in 2D with combined displacement and phase field output"""
    modes1: int
    modes2: int
    width: int

    @nn.compact
    def __call__(self, x):
        # x shape: (batch, time_steps, grid_size, grid_size, 7)
        print('x.shape: ', x.shape)
        batch_size, gx, gy, _ = x.shape
        
        print('gx:', gx)
        print('gy: ', gy)

        # Reshape input for initial Dense layer
        x = x.reshape(-1, x.shape[-1])  # Reshape to (batch*time*gx*gy, 7)
        
        # Project input features to width
        x = nn.Dense(features=self.width)(x)
        x = nn.gelu(x)
        
        # Reshape back to spatial-temporal structure
        x = x.reshape(batch_size, gx, gy, self.width)
        
        # Switch to channel-first format
        x = jnp.transpose(x, (0, 3, 1, 2))  # (batch, width, x, y)

        print('x.shape: ', x.shape)
        # Six Fourier layers
        for i in range(n_blocks):
            
            x1 = SpectralConv2d(
                self.width, 
                self.width, 
                self.modes1, 
                self.modes2)(x)
            print('x1.shape', x1.shape)
            
            x2 = SimpleConv2d(self.width)(x)

            print('x.shape', x.shape)
            print('x2.shape', x2.shape)

            x = x1 + x2
            if i < n_blocks - 1:  # Apply ReLU to all but last Fourier layer
                x = nn.gelu(x)

        # Switch back to channel-last format
        x = jnp.transpose(x, (0, 2, 3, 1))  # (batch, x, y, channel)
        
        # Reshape for Dense layers
        x = x.reshape(-1, self.width)
        # Projection layers # change in this version: removing the project layers
        x = nn.Dense(features=128)(x)
        x = nn.gelu(x)
        x = nn.Dense(features=64)(x)
        x = nn.gelu(x)
        x = nn.Dense(features=1)(x)  # Output 2 channels: 1 for displacement_x, 1 for displacement_y
        #x = nn.sigmoid(x)
        # Reshape back to original dimensions
        x = x.reshape(batch_size, gx, gy, 1) #1 instead of 2
        return x




def _minmax_norm(a):
    a_min = a.min()
    a_max = a.max()
    denom = (a_max - a_min)
    return (a - a_min) / denom



def load_case(train_path, test_path):
    dt = np.load(train_path)
    de = np.load(test_path)

    e_tr = _minmax_norm(dt['e_field'])
    e_te = _minmax_norm(de['e_field'])

    pf_tr = dt['phase_field']
    pf_te = de['phase_field']

    init_tr   = pf_tr[:, 0, ...]
    target_tr = pf_tr[:, -1, ...]
    init_te   = pf_te[:, 0, ...]
    target_te = pf_te[:, -1, ...]

    return {
        'e_tr': e_tr, 'e_te': e_te,
        'init_tr': init_tr, 'target_tr': target_tr,
        'init_te': init_te, 'target_te': target_te}


def load_data(train_path1, train_path2, train_path3, train_path4, test_path1, \
    test_path2, test_path3, test_path4, num_train=80, num_test=18, time_steps=44, subsample_factor=4):
    data_train = np.load(train_path1) 
    data_test = np.load(test_path1)


    # ---- Specify your paths here ----
    train_paths = [train_path1, train_path2, train_path3, train_path4]
    test_paths  = [test_path1,  test_path2,  test_path3,  test_path4]

    # ---- Loop over cases and collect ----
    all_e_tr, all_e_te = [], []
    all_init_tr, all_target_tr = [], []
    all_init_te, all_target_te = [], []

    for tp, ep in zip(train_paths, test_paths):
        out = load_case(tp, ep)
        all_e_tr.append(out['e_tr']);          all_e_te.append(out['e_te'])
        all_init_tr.append(out['init_tr']);    all_target_tr.append(out['target_tr'])
        all_init_te.append(out['init_te']);    all_target_te.append(out['target_te'])

    # ---- Concatenate along batch dimension ----
    e_field_tr = np.concatenate(all_e_tr, axis=0)
    e_field_te = np.concatenate(all_e_te, axis=0)

    initial_phase_tr = np.concatenate(all_init_tr, axis=0)
    target_phase_tr  = np.concatenate(all_target_tr, axis=0)

    initial_phase_te = np.concatenate(all_init_te, axis=0)
    target_phase_te  = np.concatenate(all_target_te, axis=0)









    grid_x = data_train['grid_x']
    grid_y = data_train['grid_y']
    grid_x = np.linspace(0, 1, 128)
    grid_y = np.linspace(0, 2, 256)
    xx, yy = np.meshgrid(grid_x, grid_y, indexing='ij')

    x_train_phase = jnp.array(initial_phase_tr)
    x_train_E = jnp.array(e_field_tr)
    
    print('x_train_phase.shape: ', x_train_phase.shape)

    N, H, W, C = x_train_phase.shape
    x_train_phase = jnp.broadcast_to( x_train_phase,(N, H, W, C))
    x_train_E = jnp.broadcast_to( x_train_E,(N, H, W, C))

    # xx has shape (T, H, W)
    base = jnp.array(xx)           # (T, H, W)
    base = base[None, :, :, None]   # (1, T, H, W, 1)

    # now make a *view* of shape (num_train, T, H, W, 1)
    grid_x_train_final = jnp.broadcast_to( base, (num_train, *base.shape[1:]) )

    base = jnp.array(yy)           # (T, H, W)
    base = base[None, :, :, None]   # (1, T, H, W, 1)
    grid_y_train_final = jnp.broadcast_to( base, (num_train, *base.shape[1:]) )


    print('x_train_phase shape: ', x_train_phase.shape)

    # Concatenate all input features for training x_train:
    x_train = jnp.concatenate([
        x_train_phase,          # (num_train, time, 64, 64, 2)
        x_train_E,
        grid_x_train_final,    # (num_train, time, 64, 64, 1)
        grid_y_train_final], axis=-1)  # Final shape: (num_train, time, 64, 64, 7)

    print('x_train done')
    # Now, prepare targets by using the subsampled phase field and applying the same spatial subsampling:
    y_train = jnp.array(target_phase_tr)
    
    
    x_test_phase= jnp.array(initial_phase_te)
    x_test_E = jnp.array(e_field_te)

    N, H, W, C = x_test_phase.shape
    x_test_phase= jnp.broadcast_to( x_test_phase,(N, H, W, C))
    x_test_E = jnp.broadcast_to( x_test_E,(N, H, W, C))

    print('x_test ', x_test_phase.shape)
    print('grid_x_train_final[:num_test] ', grid_x_train_final[:num_test].shape)

    x_test = jnp.concatenate([
        x_test_phase,
        x_test_E,
        grid_x_train_final[:num_test],    
        grid_y_train_final[:num_test]
    ], axis=-1)
    
    # For test targets, use the subsampled temporal dimension:
    y_test = jnp.array(target_phase_te)
    
    print(f"\nData shapes:")
    print(f"x_train: {x_train.shape}")  # Should be (num_train, subsampled_time, 64, 64, 7)
    print(f"y_train: {y_train.shape}")  # Should be (num_train, subsampled_time, 64, 64, 2)
    print(f"x_test: {x_test.shape}")    # Depending on test subsampling (e.g., (num_test, subsampled_time, 128, 128, 7))
    print(f"y_test: {y_test.shape}")    # Should be (num_test, subsampled_time, 128, 128, 2) if using phase_field_train
    
    return x_train, y_train, x_test, y_test


def FNO_main_with_widths(train_path1, train_path2, train_path3, train_path4,\
 test_path1, test_path2, test_path3, test_path4, widths, save_path=None):
    
    setup_logging()
    num_train = 3600
    num_test = 400
    batch_size = 32 #
    epochs = 2000 #3000 
    time_steps = 1 #30
    subsample_factor = 1 # New parameter for subsampling #change
    subsampled_time_steps = time_steps // subsample_factor
    
    modes = (32, 48) # int(11/2) + 1  

    # Load and preprocess data
    print("Loading data...")
    x_train, y_train, x_test, y_test = load_data(
        train_path1, train_path2, train_path3, train_path4,\
        test_path1, test_path2, test_path3, test_path4, num_train=num_train, num_test=num_test, time_steps=time_steps, subsample_factor=subsample_factor)
    
    # Normalize data
    x_normalizer = RangeNormalizer(x_train)
    x_train = x_normalizer.encode(x_train)
    x_test = x_normalizer.encode(x_test)
    

    start_training_time = time.time()

    # Loop through each specified width
    for width in widths:
        print(f"\nTraining with width: {width}")
        # Initialize model and training state
        model = FNO2d(modes[0], modes[1], width)
        rng = random.PRNGKey(0)
        
        # Initialize model state
        rng, init_rng = random.split(rng)
        
        # Create RNG dict for initialization
        rngs = {'params': init_rng}
        for i in range(n_blocks):
            rngs[f'spectral_{i}'] = random.fold_in(init_rng, i)
            
        variables = model.init(init_rng, jnp.ones((1, 128, 256, 4)))
        params = variables['params']

        def count_params(params_pytree):
            leaves = tree_util.tree_leaves(params_pytree)
            return sum(np.prod(p.shape) for p in leaves)

        total_params = count_params(params)
        print(f"Total parameters: {total_params:,}")  
        
        initial_learning_rate = 3e-4

        weight_decay = 1e-4   # try 1e-3, 1e-4, 1e-5, etc.
        
        scheduler_fn = optax.schedules.exponential_decay(init_value=initial_learning_rate, transition_steps=2000, decay_rate=0.96)
        tx = optax.adamw(scheduler_fn, weight_decay=weight_decay)


        # Create training state
        state = TrainingState(
            params=params,
            opt_state=tx.init(params),
            rng=rng,
            step=0)

        # Training loop
        best_test_loss = float('inf')
        train_losses = []
        test_losses = []
        test_mse_list = []
        train_mse_list = []

        for epoch in range(epochs):
        
            rng, step_key = random.split(rng)
            state, train_loss, train_mse = train_epoch(state, model, (x_train, y_train), batch_size, tx, step_key)
            test_loss, test_mse = evaluate(state, model, (x_test, y_test), batch_size)

            # Save losses for plotting later
            train_losses.append(float(train_loss))
            train_mse_list.append(float(train_mse))
            test_losses.append(float(test_loss))
            test_mse_list.append(float(test_mse))


            # Print progress every 10 epochs
            if epoch % 10 == 0:

                logging.info(f"Epoch {epoch} - Train Loss: {float(train_loss):.6f}, Test Loss: {float(test_loss):.6f}")



            # --- EARLY STOPPING CHECK ---
            stop_threshold = 6e-5
            if test_loss < stop_threshold:
                logging.info(f"Stopping early at epoch {epoch} since test loss {float(test_loss):.6f} < {stop_threshold:.1e}")
                print(f"Early stopping: test loss {float(test_loss):.6f} < {stop_threshold:.1e}")
                break



            # Save best model if test loss improves
            if test_loss < best_test_loss:
                best_test_loss = test_loss
                best_state = state
                if save_path:
                    os.makedirs(save_path, exist_ok=True)
                    model_path = os.path.join(save_path, f'best_model_width_{width}.pkl')
                    with open(model_path, 'wb') as f:
                        state_dict = {
                            'params': state.params,
                            'step': state.step,
                        }
                        np.save(f, state_dict)



        end_training_time = time.time()
        total_trainingtime = end_training_time - start_training_time
        print('Total training time is: ', total_trainingtime)


        save_loss_plot(train_mse_list, test_mse_list, width, 'mse_plot')
        save_loss_plot(train_losses, test_losses, width, 'mae_plot')
        plot_test_results(best_state, model, x_test, y_test, 100)
        
        
        #rngs = {f'spectral_{i}': random.fold_in(state.rng, i) for i in range(n_blocks)}
        #predictions = model.apply({'params': state.params}, x_test)

        #plot_mse_per_sample(predictions, y_test)

        logging.info(f"Finished training width {width}. Best test loss: {best_test_loss:.6f}")
                                                                                
train_path1 = "../../data/dataset2/train_case1.npz"
train_path2 = "../../data/dataset2/train_case2.npz"
train_path3 = "../../data/dataset2/train_case3.npz"
train_path4 = "../../data/dataset2/train_case4.npz"

test_path1 = "../../data/dataset2/test_case1.npz"
test_path2 = "../../data/dataset2/test_case2.npz"
test_path3 = "../../data/dataset2/test_case3.npz"
test_path4 = "../../data/dataset2/test_case4.npz"


widths = [64]  #
save_dir = './results_width'
FNO_main_with_widths(train_path1, train_path2, train_path3, train_path4, test_path1, test_path2, test_path3,\
test_path4, widths, save_dir)
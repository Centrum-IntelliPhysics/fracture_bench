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



n_blocks = 4

def setup_logging():
    if not os.path.exists('plots'):
        os.makedirs('plots')

    logging.basicConfig(
        filename='logs.txt',
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s' )
    

def save_loss_plot(train_losses, test_losses, width):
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
    plt.savefig(f"{outdir}/loss_epoch_fno.png", dpi=300, bbox_inches='tight')
    plt.close()   
    

@partial(jit, static_argnums=(1, 2))
def train_step(state, model, tx, batch, mask):
    """Performs a single training step"""
    x, y = batch
    
    def loss_fn(params):
        rngs = {}
        for i in range(n_blocks):
            rngs[f'spectral_{i}'] = random.fold_in(state.rng, i)
        
        pred = model.apply({'params': params}, x, rngs=rngs)
        error = (pred[..., :2] - y[..., :2]) ** 2
        print('error shape 1: ', error.shape)
        error = (pred-y) ** 2
        print('error shape 2: ', error.shape)
        masked_error = error * mask  # Only count errors where mask == True
        phase_loss = jnp.mean(masked_error)
        return phase_loss
        

    grad_fn = jax.value_and_grad(loss_fn)
    loss, grads = grad_fn(state.params)
    
    updates, opt_state = tx.update(grads, state.opt_state, params=state.params)
    params = optax.apply_updates(state.params, updates)
    
    new_rng = random.fold_in(state.rng, state.step)
    
    return state._replace( params=params, opt_state=opt_state, step=state.step + 1, rng=new_rng), loss

            
def plot_test_results(state, model, x_test, y_test, y_normalizer, mask, num_samples=5):
    sample_idx = [0, 9]
    sample_idx = jnp.array(sample_idx)

    x_sample = x_test[sample_idx]
    y_sample = y_test[sample_idx]

    #del x_test, y_test

    start_time = time.time()

    rngs = {f'spectral_{i}': random.fold_in(state.rng, i) for i in range(n_blocks)}
    predictions = model.apply({'params': state.params}, x_sample, rngs=rngs)

    end_time = time.time()
    infer_time = end_time - start_time

    print(f'Inference time for {len(sample_idx)} samples: {infer_time:.4f} seconds')


    y_sample_decoded_un = y_normalizer.decode(y_sample)
    predictions_decoded_un = y_normalizer.decode(predictions)
    y_sample_decoded = y_sample_decoded_un * mask
    #del x_sample, y_sample, predictions, y_sample_decoded_un

    predictions_decoded = predictions_decoded_un * mask
    #del predictions_decoded_un
    outdir = "plots_fno"
    os.makedirs(outdir, exist_ok=True)

    f = 43
    channels = slice(0, 2)

    # Plot results for each sample
    for idx_in_batch, orig_idx in enumerate(sample_idx):
        
        # Calculate magnitude of vectors (phase field)
        true_mag = np.sqrt(np.sum(y_sample_decoded[idx_in_batch, -1, :, :, channels]**2, axis=-1))
        pred_mag = np.sqrt(np.sum(predictions_decoded[idx_in_batch, -1, :, :, channels]**2, axis=-1))
        error = np.abs(true_mag - pred_mag)
        
        
        print('max_error is for sample 1 is: ', error.max())
        
        imgs = [true_mag, pred_mag, error]
        # Set common color scale
        vmin, vmax = 0 , 1
        titles = ["True","Prediction", "Abs Error" ]

        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        plt.subplots_adjust(wspace=0.1, bottom=0.1)
        # --- Panel 0: true 20g, own colorbar ---
        im0 = axes[0].imshow(
        imgs[0], cmap="seismic", extent=[-1.1, 1.1, -1.1, 1.1],
        origin="lower", vmin=0, vmax=1
            )

        for ax in axes:
            hole = Circle(
                (0, 0),           # center
                0.515,              # radius
                transform=ax.transData,
                facecolor='white',
                edgecolor='none',
                zorder=30        # draw on top
            )
            ax.add_patch(hole)
        axes[0].axis("off")
        axes[0].set_title(titles[0], fontsize=28)
        cbar0 = fig.colorbar(
            im0, ax=axes[0], orientation="vertical",
            fraction=0.1, pad=0.01
        )
   
        im1 = axes[1].imshow(
            imgs[1], cmap="seismic", extent=[-1.1, 1.1, -1.1, 1.1],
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
            imgs[2], cmap="Oranges", extent=[-1.1, 1.1, -1.1, 1.1],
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


class SpectralConv3d(eqx.Module):

    wr_x: jax.Array
    wi_x: jax.Array
    wr_y: jax.Array
    wi_y: jax.Array
    wr_z: jax.Array
    wi_z: jax.Array


    in_channels: int
    out_channels: int
    modes1: int
    modes2: int
    modes3: int

    def __init__(
            self,
            in_channels,
            out_channels,
            modes1,
            modes2,
            modes3,
            *,
            key,
    ):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        self.modes3 = modes3
        
        
        scale = 1.0 / (in_channels * out_channels)
        keys = jax.random.split(key, 8)  # Split into 8 keys for real and imag parts
        

        in_ch = in_channels
        out_ch = out_channels

        # three weight tensors, one per axis
        self.wr_x = jax.random.uniform(keys[0], (in_ch, out_ch, modes1), minval=-scale, maxval=+scale)
        self.wi_x = jax.random.uniform(keys[1], (in_ch, out_ch, modes1), minval=-scale, maxval=+scale)
        self.wr_y = jax.random.uniform(keys[2], (in_ch, out_ch, modes2), minval=-scale, maxval=+scale)
        self.wi_y = jax.random.uniform(keys[3], (in_ch, out_ch, modes2),minval=-scale, maxval=+scale)
        self.wr_z = jax.random.uniform(keys[4], (in_ch, out_ch, modes3), minval=-scale, maxval=+scale)
        self.wi_z = jax.random.uniform(keys[5], (in_ch, out_ch, modes3), minval=-scale, maxval=+scale)

    def complex_mult3d(self, x_hat, weights_real, weights_imag):
        weights = weights_real + 1j * weights_imag
        print('x_hat.shape: ', x_hat.shape)
        print('weights.shape: ', weights.shape)
        return jnp.einsum("bixyz,ioxyz->boxyz", x_hat, weights)
        
        
    def __call__(self, x):
        # x: (B, in_ch, X, Y, Z)
        # --- along Z axis ---
        x_ftz = jnp.fft.rfft(x, axis=-1)
        out_z = jnp.zeros_like(x_ftz)
        slz = [slice(None)]*x_ftz.ndim; slz[-1] = slice(0, self.modes3)
        Wz = self.wr_z + 1j*self.wi_z  # (in_ch,out_ch,modes3)
        block_z = jnp.einsum('bixyz,ioz->boxyz', x_ftz[tuple(slz)], Wz)
        out_z = out_z.at[tuple(slz)].set(block_z)
        xz = jnp.fft.irfft(out_z, n=x.shape[-1], axis=-1)

        # --- along Y axis ---
        x_fty = jnp.fft.rfft(x, axis=-2)
        out_y = jnp.zeros_like(x_fty)
        sly = [slice(None)]*x_fty.ndim; sly[-2] = slice(0, self.modes2)
        Wy = self.wr_y + 1j*self.wi_y
        block_y = jnp.einsum('bixyz,ioy->boxyz', x_fty[tuple(sly)], Wy)
        out_y = out_y.at[tuple(sly)].set(block_y)
        xy = jnp.fft.irfft(out_y, n=x.shape[-2], axis=-2)

        # --- along X axis ---
        x_ftx = jnp.fft.rfft(x, axis=-3)
        out_x = jnp.zeros_like(x_ftx)
        slx = [slice(None)]*x_ftx.ndim; slx[-3] = slice(0, self.modes1)
        Wx = self.wr_x + 1j*self.wi_x
        block_x = jnp.einsum('bixyz,iox->boxyz', x_ftx[tuple(slx)], Wx)
        out_x = out_x.at[tuple(slx)].set(block_x)
        xx = jnp.fft.irfft(out_x, n=x.shape[-3], axis=-3)

        # sum the three partial reconstructions
        return xx + xy + xz


class SimpleConv3d(nn.Module):
    """Simple 3D convolution that maintains input dimensions"""
    out_channels: int

    @nn.compact
    def __call__(self, x):
        kernel_init = nn.initializers.lecun_normal()
        kernel_shape = (1, 1, 1, x.shape[1], self.out_channels)
        kernel = self.param('kernel', kernel_init, kernel_shape)
        y = jax.lax.conv_general_dilated(
            x,
            kernel,
            window_strides=(1, 1, 1),
            padding='SAME',
            dimension_numbers=('NCDHW', 'DHWIO', 'NCDHW'))
        return y



class TrainingState(NamedTuple):
    """Container for training state"""
    params: dict
    opt_state: optax.OptState
    rng: jnp.ndarray
    step: int



@partial(jit, static_argnums=(1,))
def eval_step(state, model, batch, mask):
    """Performs a single evaluation step"""
    x, y = batch
    
    # Create RNG dict for all spectral layers
    rngs = {}
    for i in range(n_blocks):
        rngs[f'spectral_{i}'] = random.fold_in(state.rng, i)
    
    pred = model.apply({'params': state.params}, x, rngs=rngs)
    loss = jnp.mean( ((pred - y) ** 2)*mask )
    return loss
    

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

def train_epoch(state, model, train_ds, batch_size, tx, key, mask):
    """Train for a single epoch using the new dataloader"""
    batch_losses = []
    x_train, y_train = train_ds
    
    # Create new key for dataloader
    key, subkey = random.split(key)
    
    for batch in dataloader(subkey, x_train, y_train, batch_size):
        state, loss = train_step(state, model, tx, batch, mask)
        batch_losses.append(loss)
    
    return state, jnp.mean(jnp.array(batch_losses))

def evaluate(state, model, test_ds, batch_size, mask):
    """Evaluate the model using the new dataloader"""
    batch_losses = []
    x_test, y_test = test_ds
    
    # For evaluation, we don't need to shuffle, but we'll use the same dataloader
    # with a fixed key for consistency
    eval_key = random.PRNGKey(0)
    
    for batch in dataloader(eval_key, x_test, y_test, batch_size):
        loss = eval_step(state, model, batch, mask)
        batch_losses.append(loss)
    
    return jnp.mean(jnp.array(batch_losses))


class FNO3d(nn.Module):
    """Fourier Neural Operator in 3D with combined displacement and phase field output"""
    modes1: int
    modes2: int
    modes3: int
    width: int

    @nn.compact
    def __call__(self, x):
        # x shape: (batch, time_steps, grid_size, grid_size, 7)
        batch_size, t, gx, gy, _ = x.shape
        
        # Reshape input for initial Dense layer
        x = x.reshape(-1, x.shape[-1])  # Reshape to (batch*time*gx*gy, 7)
        
        # Project input features to width
        x = nn.Dense(features=self.width)(x)
        x = nn.relu(x)
        
        # Reshape back to spatial-temporal structure
        x = x.reshape(batch_size, t, gx, gy, self.width)
        
        # Switch to channel-first format
        x = jnp.transpose(x, (0, 4, 1, 2, 3))  # (batch, channel, time, x, y)

        # Six Fourier layers
        for i in range(n_blocks):
            spectral_key = self.make_rng(f'spectral_{i}')
            
            x1 = SpectralConv3d(
                self.width, 
                self.width, 
                self.modes1, 
                self.modes2, 
                self.modes3,
                key=spectral_key
            )(x)
            x2 = SimpleConv3d(self.width)(x)
            x = x1 + x2
            if i < n_blocks - 1:  # Apply ReLU to all but last Fourier layer
                x = nn.relu(x)

        # Switch back to channel-last format
        x = jnp.transpose(x, (0, 2, 3, 4, 1))  # (batch, time, x, y, channel)
        
        # Reshape for Dense layers
        x = x.reshape(-1, self.width)
        # Projection layers
        x = nn.Dense(features=128)(x)
        x = nn.relu(x)
        x = nn.Dense(features=64)(x)
        x = nn.relu(x)
        x = nn.Dense(features=2)(x)  # Output 2 channels: 1 for displacement_x, 1 for displacement_y
        x = nn.tanh(x)
        # Reshape back to original dimensions
        x = x.reshape(batch_size, t, gx, gy, 2)
        return x

def load_data(file_path, num_train=80, num_test=18, time_steps=44, subsample_factor=4):
    data = np.load(file_path)
    print("Loading data shapes:")
    print(f"grid_x shape: {data['grid_x'].shape}")
    print(f"grid_y shape: {data['grid_y'].shape}")
    print(f"displacement_field shape: {data['displacement_field'].shape}")
    print(f"phase_field shape: {data['phase_field'].shape}")
    
    # Load and scale the data
    displacement_field = data['displacement_field'] * 10000
    phase_field = data['phase_field']
    grid_x = data['grid_x']
    grid_y = data['grid_y']
    
    mask = (grid_x**2 + grid_y**2) >= 0.25  # True outside the hole
    mask = jnp.array(mask)                  # Convert to a JAX array
    mask_expanded = mask[None, None, :, :, None]  # Expand dims for broadcasting
    
    # Apply the mask to set values inside the hole to zero
    displacement_field = displacement_field * mask_expanded
    phase_field = phase_field * mask_expanded
    
    # Subsample the temporal dimension
    subsampled_time_steps = time_steps // subsample_factor
    displacement_field = displacement_field[:, ::subsample_factor]
    phase_field = phase_field[:, ::subsample_factor]

    # Create time grid using the subsampled spatial grid:
    t = np.linspace(0, 1, subsampled_time_steps)
    tt, xx, yy = np.meshgrid(t, grid_x[0, :], grid_y[:, 0], indexing='ij')

    # Prepare training field data: input (x) and target (y)
    # For x_train, we use the initial displacement (and tile it over time) and grid info.
    x_train_disp = jnp.array(displacement_field[:num_train, 0:1])
    
    N, _, H, W, C = x_train_disp.shape
    x_train_disp = jnp.broadcast_to( x_train_disp,(N, subsampled_time_steps, H, W, C))

    # xx has shape (T, H, W)
    base = jnp.array(xx)           # (T, H, W)
    base = base[None, :, :, :, None]   # (1, T, H, W, 1)

    # now make a *view* of shape (num_train, T, H, W, 1)
    grid_x_train_final = jnp.broadcast_to( base, (num_train, *base.shape[1:]) )

    base = jnp.array(yy)           # (T, H, W)
    base = base[None, :, :, :, None]   # (1, T, H, W, 1)
    grid_y_train_final = jnp.broadcast_to( base, (num_train, *base.shape[1:]) )

    base = jnp.array(tt)           # (T, H, W)
    base = base[None, :, :, :, None]   # (1, T, H, W, 1)
    grid_t_train = jnp.broadcast_to( base, (num_train, *base.shape[1:]) )

    # Concatenate all input features for training x_train:
    x_train = jnp.concatenate([
        x_train_disp,          # (num_train, time, 64, 64, 2)
        grid_x_train_final,    # (num_train, time, 64, 64, 1)
        grid_y_train_final,    # (num_train, time, 64, 64, 1)
        grid_t_train           # (num_train, time, 64, 64, 1)
    ], axis=-1)  # Final shape: (num_train, time, 64, 64, 7)

    # Now, prepare targets by using the subsampled phase field and applying the same spatial subsampling:
    y_train = jnp.array(phase_field[:num_train])
    x_test_disp = jnp.array(displacement_field[num_train:num_train+num_test, 0:1])

    N, _, H, W, C = x_test_disp.shape
    x_test_disp = jnp.broadcast_to( x_test_disp,(N, subsampled_time_steps, H, W, C))

    x_test = jnp.concatenate([
        x_test_disp,
        grid_x_train_final[:num_test],    
        grid_y_train_final[:num_test],    
        grid_t_train[:num_test] 
    ], axis=-1)
    
    # For test targets, use the subsampled temporal dimension:
    y_test = jnp.array(phase_field[num_train:num_train+num_test])
    
    print(f"\nData shapes:")
    print(f"x_train: {x_train.shape}")  # Should be (num_train, subsampled_time, 64, 64, 7)
    print(f"y_train: {y_train.shape}")  # Should be (num_train, subsampled_time, 64, 64, 2)
    print(f"x_test: {x_test.shape}")    # Depending on test subsampling (e.g., (num_test, subsampled_time, 128, 128, 7))
    print(f"y_test: {y_test.shape}")    # Should be (num_test, subsampled_time, 128, 128, 2) if using phase_field_train
    
    return x_train, y_train, x_test, y_test, mask_expanded


def FNO_main_with_widths(data_path, widths, save_path=None):
    
    setup_logging()
    num_train = 900
    num_test = 100
    batch_size = 4
    epochs = 10000 
    time_steps = 44
    subsample_factor = 2  # New parameter for subsampling #change
    subsampled_time_steps = time_steps // subsample_factor
    
    modes = (12, 40, 40) # int(11/2) + 1  #change

    # Load and preprocess data
    print("Loading data...")
    x_train, y_train, x_test, y_test, mask = load_data(
        data_path, num_train=num_train, num_test=num_test, time_steps=time_steps, subsample_factor=subsample_factor)
    
    # Normalize data
    x_normalizer = RangeNormalizer(x_train)
    x_train = x_normalizer.encode(x_train)
    x_test = x_normalizer.encode(x_test)
    
    y_normalizer = RangeNormalizer(y_train)
    y_train = y_normalizer.encode(y_train)
    y_test = y_normalizer.encode(y_test)

    start_training_time = time.time()

    # Loop through each specified width
    for width in widths:
        print(f"\nTraining with width: {width}")
        # Initialize model and training state
        model = FNO3d(modes[0], modes[1], modes[2], width)
        rng = random.PRNGKey(0)
        
        # Initialize model state
        rng, init_rng = random.split(rng)
        
        # Create RNG dict for initialization
        rngs = {'params': init_rng}
        for i in range(n_blocks):
            rngs[f'spectral_{i}'] = random.fold_in(init_rng, i)
            
        variables = model.init(init_rng, jnp.ones((1, subsampled_time_steps, 128, 128, 5)))
        params = variables['params']

        def count_params(params_pytree):
            leaves = tree_util.tree_leaves(params_pytree)
            return sum(np.prod(p.shape) for p in leaves)

        total_params = count_params(params)
        print(f"Total parameters: {total_params:,}")  
        
        initial_learning_rate = 1e-3

        scheduler_fn = optax.cosine_decay_schedule(
        init_value=initial_learning_rate,
        decay_steps=1000, alpha=0.3)

        weight_decay = 1e-4   # try 1e-3, 1e-4, 1e-5, etc.

        # 3. create AdamW instead of Adam
        tx = optax.adamw(learning_rate=scheduler_fn, weight_decay=weight_decay)
        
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

        for epoch in range(epochs):
        
            rng, step_key = random.split(rng)
            state, train_loss = train_epoch(state, model, (x_train, y_train), batch_size, tx, step_key, mask)
            test_loss = evaluate(state, model, (x_test, y_test), batch_size, mask)

            # Save losses for plotting later
            train_losses.append(float(train_loss))
            test_losses.append(float(test_loss))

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


        save_loss_plot(train_losses, test_losses, width)
        plot_test_results(best_state, model, x_test, y_test, y_normalizer, mask, 100)
        
        
        #rngs = {f'spectral_{i}': random.fold_in(state.rng, i) for i in range(n_blocks)}
        #predictions = model.apply({'params': state.params}, x_test, rngs=rngs)

        #plot_mse_per_sample(predictions, y_test)

        logging.info(f"Finished training width {width}. Best test loss: {best_test_loss:.6f}")
                                                                                
data_path = '../../../data/dataset1/processed_1000simulation_data_structured_128pixels.npz'
widths = [2*84]  #change
save_dir = './results_width'
FNO_main_with_widths(data_path, widths, save_dir)
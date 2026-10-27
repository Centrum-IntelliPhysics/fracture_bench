import jax
import jax.numpy as jnp
import time
from flax import linen as nn
from flax.training import train_state  
import optax
from typing import Sequence
import numpy as np
import os
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from datetime import datetime
import logging

def setup_logging():
    """Set up logging directory and configuration"""
    if not os.path.exists('plots_deeponet'):
        os.makedirs('plots_deeponet')

    logging.basicConfig( filename='logs_deeponet.txt', level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

import os
#print(os.listdir('fonts'))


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


   
def save_loss_plot(train_losses, test_losses, p):
    mse_data = {'train_mse': train_losses, 'test_mse': test_losses, 'epochs': len(train_losses)}
    np.save(f'mse_data_p.npy', mse_data)
    plt.figure(figsize=(6, 4))
    
    plt.plot(train_losses, color='blue', linewidth=1, label='Training Loss')
    plt.plot(test_losses, color='red', linewidth=1, label='Test Loss')
    
    # Labels and formatting
    plt.xlabel('Epoch', fontsize=12, fontweight='bold')
    plt.ylabel('Loss', fontsize=12, fontweight='bold')
    plt.yscale('log')
    
    # Legend and grid
    plt.legend()
    plt.grid(True, alpha=0.5)
    
    # Title
    plt.title(f'DeepONet Loss vs Epoch (p={p})', fontsize=14, fontweight='bold')
    
    # Save high quality
    plt.tight_layout()
    plt.savefig('plots_deeponet/loss_epoch_deeponet.png', dpi=300, bbox_inches='tight')
    plt.savefig('plots_deeponet/loss_epoch_deeponet.pdf', bbox_inches='tight')
    plt.close()    
    



def test_sample_mse_and_plot(state, model, test_data, mask):  

    branch_test, trunk_inputs, phase_test = test_data

    num_samples = branch_test.shape[0]
    print('num_samples : ', num_samples)
    branch_subset = branch_test[:num_samples]

    start_infer = time.time()
    predictions = state.apply_fn({'params': state.params}, branch_subset, trunk_inputs , 
        train=False,  # Disable dropout for inference
        rngs={'dropout': jax.random.PRNGKey(0)})
    end_infer = time.time()
    total_infer = end_infer - start_infer
    print(f"Time for inferring {num_samples} samples: {total_infer:.6f} s")

    batch_size, num_points, num_channels = predictions.shape
    _, _, h, w, _ = mask.shape
    
    # Create the mask directly in the right shape
    # Extract the spatial mask and repeat for all timesteps and channels
    spatial_mask = mask[0, 0, :, :, 0]  # (h, w)
    num_timesteps = num_points // (h * w)
    
    # One-step reshaping and broadcasting
    reshaped_mask = jnp.tile(spatial_mask, (num_timesteps, 1, 1))  # (timesteps, h, w)
    reshaped_mask = reshaped_mask.reshape(1, num_points, 1)  # (1, timesteps*h*w, 1)
    reshaped_mask = jnp.broadcast_to(reshaped_mask, (batch_size, num_points, num_channels))  # (batch, points, channels)
    
    predictions = predictions * reshaped_mask
    # Calculate MSE for each sample
    sample_mse = jnp.mean((predictions - phase_test) ** 2, axis=tuple(range(1, predictions.ndim)))
    
    # Convert to numpy
    sample_mse_np = np.array(sample_mse)
    
    filename = f'test_sample_mse.npy'
    np.save(filename, sample_mse_np)
    
    # Plot
    plt.figure(figsize=(6, 4))
    plt.plot(sample_mse_np, 'o', markersize=4, alpha=0.7, markerfacecolor='green', markeredgecolor='black')
    plt.xlabel('sample index', fontsize=12, fontweight='bold')
    plt.ylabel('MSE', fontsize=12, fontweight='bold')
    plt.yscale('log')
    plt.grid(True, alpha=0.3)
    plt.title(f'Test MSE per Sample for DeepONet', fontsize=14, fontweight='bold')
    
    # Save plot
    os.makedirs('plots_deeponet', exist_ok=True)
    plot_filename = f'plots_deeponet/test_sample_mse'

    mean_mse = np.mean(sample_mse_np)

    # plot the mean as a dashed red line
    plt.axhline(mean_mse,
                color='red',
                linestyle='--',
                linewidth=2,
                label=f'Mean MSE = {mean_mse:.1e}')

    plt.legend()
    plt.show()

    plt.tight_layout()
    plt.savefig(f'{plot_filename}.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{plot_filename}.pdf', bbox_inches='tight')
    print('mse plot saved')
    plt.close()
    
    std_mse = np.std(sample_mse_np)
    print(f"Test MSE: {mean_mse:.6f} ± {std_mse:.6f}")
    print(f"Saved {len(sample_mse_np)} sample MSEs to {filename}")
    print(f"Saved plot to {plot_filename}.png/.pdf")
    return sample_mse_np  


def plot_test_results(state, model, test_data, mask, num_samples = 5):
   
    branch_test, trunk_inputs, phase_test = test_data
    num_samples = 100

    branch_subset = branch_test[:num_samples]
    predictions = state.apply_fn({'params': state.params}, branch_subset, trunk_inputs, 
        train=False,  # Disable dropout for inference
        rngs={'dropout': jax.random.PRNGKey(0)} )

     # Simplified mask reshaping
    batch_size, num_points, num_channels = predictions.shape
    _, _, h, w, _ = mask.shape
    spatial_mask = mask[0, 0, :, :, 0]  # (h, w)
    num_timesteps = num_points // (h * w)
    # One-step reshaping and broadcasting
    reshaped_mask = jnp.tile(spatial_mask, (num_timesteps, 1, 1))  # (timesteps, h, w)
    reshaped_mask = reshaped_mask.reshape(1, num_points, 1)  # (1, timesteps*h*w, 1)
    reshaped_mask = jnp.broadcast_to(reshaped_mask, (batch_size, num_points, num_channels))  # (batch, points, channels)
    
    predictions = predictions * reshaped_mask
    unique_t = np.unique(trunk_inputs[:, 0])
    num_timesteps = len(unique_t)
    spatial_size = int(np.sqrt(len(trunk_inputs) / num_timesteps))
    
    # Reshape predictions and ground truth
    predictions_reshaped = predictions.reshape(num_samples, num_timesteps, spatial_size, spatial_size, 2)
    ground_truth_reshaped = phase_test[:num_samples].reshape(num_samples, num_timesteps, spatial_size, spatial_size, 2)
    
    outdir = "plots_deeponet"
    os.makedirs(outdir, exist_ok=True)

    sample_idx = [0, 9]
    f = 43
    # Plot results for each sample
    for i in sample_idx:
        
        # Calculate magnitude of vectors (phase field)
        true_mag = np.sqrt(np.sum(ground_truth_reshaped[i, -1, :, :, :]**2, axis=-1))
        pred_mag = np.sqrt(np.sum(predictions_reshaped[i, -1, :, :, :]**2, axis=-1))
        error = np.abs(true_mag - pred_mag)
        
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

        filename = f"DON_PF_sample{i+1}_fr_{f}.jpg"
        filepath = os.path.join(outdir, filename)
        plt.savefig(filepath, dpi=300)
        plt.show()



import flax.linen as nn
import jax.nn.initializers as init

class DenseNet(nn.Module):
    layersizes: Sequence[int]
    activation: callable = nn.gelu

    @nn.compact
    def __call__(self, x):
        for size in self.layersizes[:-1]:
            x = nn.Dense( features=size,  kernel_init=init.he_normal(),  bias_init=init.zeros  )(x)
            x = self.activation(x)
        x = nn.Dense( features=self.layersizes[-1], kernel_init=init.he_normal(), bias_init=init.zeros)(x)
        return x



class CNNBranchNet(nn.Module):
    final_dim: int  # Output dimension (p value)
    
    @nn.compact
    def __call__(self, x, train: bool = True):
        # We're receiving a flattened input
        batch_size = x.shape[0]
        
        # Reshape input from (batch, pixels*features) to (batch, height, width, features)
        # Assuming the input is a flattened 64x64 grid with 4 features per pixel
        x = x.reshape(batch_size, 128, 128, 4)  # Reshape to structured grid format
        
        # CNN layers
        x = nn.Conv(features=16, kernel_size=(2, 2), strides=(1, 1), padding='SAME')(x)
        x = nn.gelu(x)
        x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2), padding='SAME')
        x = nn.Conv(features=32, kernel_size=(2, 2), strides=(1, 1), padding='SAME')(x)
        x = nn.gelu(x)
        x = nn.Conv(features=64, kernel_size=(3, 3), strides=(2, 2), padding='SAME')(x)
        x = nn.gelu(x)
        x = nn.Dropout(rate= 0.2 , deterministic=not train)(x)
        x = nn.Conv(features=128, kernel_size=(3, 3), strides=(2, 2), padding='SAME')(x)
        x = nn.gelu(x)
        x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2), padding='SAME')
        x = nn.Conv(features=256, kernel_size=(3, 3), strides=(2, 2), padding='SAME')(x)
        x = nn.gelu(x)
        x = nn.Dropout(rate= 0.2 , deterministic=not train)(x)
        
        # Global average pooling
        x = jnp.mean(x, axis=(1, 2))
        
        # Final dense layers to get to output size
        x = nn.Dense(features=512)(x)
        x = nn.gelu(x)
        
        # IMPORTANT: Output p dimensions to match the original DeepONet architecture
        # The DeepONet class will reshape this to (batch, 2, p//2)
        x = nn.Dense(features=self.final_dim)(x)
        
        return x


def prepare_data(data_path, num_train=370, num_test=70, subsample_factor=4, timestep_factor=4, normalize=True):
    
    data = np.load(data_path)
    
    # Load and preprocess data
    displacement_field = data['displacement_field'] * 10000  # shape: (num_samples, timesteps, H, W, 2)
    phase_field = data['phase_field']
    grid_x = data['grid_x']
    grid_y = data['grid_y']
    time_steps = data['time_steps']

    mask = (grid_x**2 + grid_y**2) >= 0.25  # True outside the hole
    mask = jnp.array(mask)                  # Convert to a JAX array
    mask_expanded = mask[None, None, :, :, None]  # Expand dims for broadcasting

    # Apply the mask to set values inside the hole to zero
    displacement_field = displacement_field * mask_expanded
    phase_field = phase_field * mask_expanded
    
    # Subsample the spatial grid
    grid_x = grid_x[::subsample_factor, ::subsample_factor]
    grid_y = grid_y[::subsample_factor, ::subsample_factor]


    mask_train = (grid_x**2 + grid_y**2) >= 0.25  # True outside the hole
    mask_train = jnp.array(mask_train)                  # Convert to a JAX array
    mask_expanded_train = mask_train[None, None, :, :, None]  # Expand dims for broadcasting
    
    # Subsample timesteps
    time_steps = time_steps[::timestep_factor]
    phase_field = phase_field[:, ::timestep_factor, ::subsample_factor, ::subsample_factor, :]
    displacement_field = displacement_field[:, ::timestep_factor, ::subsample_factor, ::subsample_factor, :]
    
    num_samples = len(phase_field)
    spatial_size = grid_x.shape[0]  # e.g., 64 if subsample_factor=2
    
    # Create reduced spatiotemporal grid with subsampled timesteps
    t = np.linspace(0, 1, len(time_steps))  # Normalize time from 0 to 1
    x = grid_x[0, :]
    y = grid_y[:, 0]
    tt, xx, yy = np.meshgrid(t, x, y, indexing='ij')
    
    # Use only initial condition for branch network: extract t=0 displacement
    initial_displacement = displacement_field[:, 0]  # shape: (num_samples, spatial_size, spatial_size, 2)
    
    # Normalize only the displacement data if required
    if normalize:
        # Compute mean and std from training samples over all pixels and both displacement channels
        disp_min = initial_displacement[:num_train].min(axis=(0, 1, 2), keepdims=True)
        disp_max = initial_displacement[:num_train].max(axis=(0, 1, 2), keepdims=True)
        # Avoid division by zero by adding a small epsilon where max equals min
        epsilon = 1e-10
        divisor = np.maximum(disp_max - disp_min, epsilon)
        
        # Apply min-max normalization to scale to [0,1] range
        initial_displacement = (initial_displacement - disp_min) / divisor

    # Expand grid coordinates (do not normalize these)
    grid_x_expanded = np.tile(grid_x[None, :, :, None], (num_samples, 1, 1, 1))
    grid_y_expanded = np.tile(grid_y[None, :, :, None], (num_samples, 1, 1, 1))
    
    # Concatenate normalized displacement with raw grid coordinates to form branch inputs
    branch_inputs = np.concatenate([
        initial_displacement,  # normalized displacement, shape: (num_samples, spatial_size, spatial_size, 2)
        grid_x_expanded,       # shape: (num_samples, spatial_size, spatial_size, 1)
        grid_y_expanded        # shape: (num_samples, spatial_size, spatial_size, 1)
    ], axis=-1)  # Resulting shape: (num_samples, spatial_size, spatial_size, 4)
    
    # Reshape branch inputs to (batch, pixels, features)
    branch_inputs_reshaped = branch_inputs.reshape(num_samples, spatial_size * spatial_size, 4)
    
    # Prepare trunk inputs (coordinates)
    trunk_inputs = np.stack([tt.flatten(), xx.flatten(), yy.flatten()], axis=-1)
    
    # Split data into training and testing sets
    branch_train = branch_inputs_reshaped[:num_train]
    branch_test = branch_inputs_reshaped[num_train:num_train + num_test]
    
    # Reshape phase_field targets to match the spatiotemporal points
    num_points = trunk_inputs.shape[0]
    phase_train = phase_field[:num_train].reshape(num_train, num_points, -1)
    phase_test = phase_field[num_train:num_train + num_test].reshape(num_test, num_points, -1)

    print('branch_train.shape: ', branch_train.shape)
    print('phase_train.shape: ', phase_train.shape)

    return (branch_train, trunk_inputs, phase_train), (branch_test, trunk_inputs, phase_test) , mask_expanded_train




# We also need to update the DeepONet model to handle this shape
class DeepONet(nn.Module):
    branch_net: nn.Module
    trunk_net: nn.Module
    output_channels: int = 2  # For phase field x and y components

    @nn.compact
    def __call__(self, branch_inputs, trunk_inputs, train: bool = True):
       
        
        batch_size, num_pixels, num_features = branch_inputs.shape
        branch_inputs_flat = branch_inputs.reshape(batch_size, -1) 

        
        # Process with branch and trunk networks
        branch_outputs = self.branch_net(branch_inputs_flat, train = train)  # (batch, p)
        trunk_outputs = self.trunk_net(trunk_inputs)          # (neval, p)

        p = branch_outputs.shape[-1] // 2  # p value from the last layer

        branch_outputs = branch_outputs.reshape(batch_size, 2, p)  # (batch_size, 2, p)
        trunk_outputs = trunk_outputs.reshape(trunk_inputs.shape[0], 2, p)  # (x_num, 2, p)

        results = jnp.einsum('bip,xip->bxi', branch_outputs, trunk_outputs)  # (batch_size, x_num, 2)
        results = jnp.tanh(results)
        return results


def create_train_state(model, key, learning_rate):
    
    branch_sample = jnp.ones((1, 128*128, 4))  # (batch, pixels, features) small sample
    trunk_sample = jnp.ones((1, 3))      # (points, coordinates)
    
    # Initialize model with dummy inputs
    variables = model.init({'params': key, 'dropout': jax.random.PRNGKey(1)}, branch_sample, trunk_sample, train = True)
    
    
    # Create optimizer
    scheduler = optax.cosine_decay_schedule(init_value=learning_rate, decay_steps=1000, alpha=0.3)
    tx = optax.adam(scheduler)
    
    # Create and return training state
    return train_state.TrainState.create(apply_fn=model.apply, params=variables['params'], tx=tx)


def create_deeponet_model(key, p=128):
    input_size = 128*128*4  # 4096 pixels (64x64) * 4 features
    
    branch_net = CNNBranchNet(final_dim=p)
    
    # Trunk network remains the same
    trunk_net = DenseNet(layersizes=[3, 256, 512, 512, p], activation=nn.gelu)
    return DeepONet(branch_net, trunk_net, output_channels=2)

@jax.jit
def train_step(state, batch, mask):

    branch_inputs, trunk_inputs, targets = batch
    
    def loss_fn(params):
        predictions = state.apply_fn( {'params': params}, branch_inputs, trunk_inputs, train=True,  # Enable dropout during training
            rngs={'dropout': jax.random.PRNGKey(0)})

         # Simplified mask reshaping
        batch_size, num_points, num_channels = predictions.shape
        _, _, h, w, _ = mask.shape
        
        # Create the mask directly in the right shape
        # Extract the spatial mask and repeat for all timesteps and channels
        spatial_mask = mask[0, 0, :, :, 0]  # (h, w)
        num_timesteps = num_points // (h * w)
        
        # One-step reshaping and broadcasting
        reshaped_mask = jnp.tile(spatial_mask, (num_timesteps, 1, 1))  # (timesteps, h, w)
        reshaped_mask = reshaped_mask.reshape(1, num_points, 1)  # (1, timesteps*h*w, 1)
        reshaped_mask = jnp.broadcast_to(reshaped_mask, (batch_size, num_points, num_channels))  # (batch, points, channels)

        #Initial_condition_error = jnp.mean (reshaped_mask[:,:h*w,:] * (predictions[:,:h*w,:] - targets[:,:h*w,:])**2 )
        mse_error = jnp.mean (reshaped_mask * (predictions - targets)**2)
        
        
        return mse_error
    
    loss, grads = jax.value_and_grad(loss_fn)(state.params)
    state = state.apply_gradients(grads=grads)
    
    return loss, state


@jax.jit
def eval_step(state, data, mask):
    """Evaluate the model on a test sample to avoid memory issues"""
    branch_inputs, trunk_inputs, targets = data
    
    predictions = state.apply_fn( {'params': state.params}, branch_inputs, trunk_inputs, train=False,  # Disable dropout during evaluation
        rngs={'dropout': jax.random.PRNGKey(0)})

     # Simplified mask reshaping
    batch_size, num_points, num_channels = predictions.shape
    _, _, h, w, _ = mask.shape
    
    # Create the mask directly in the right shape
    # Extract the spatial mask and repeat for all timesteps and channels
    spatial_mask = mask[0, 0, :, :, 0]  # (h, w)
    num_timesteps = num_points // (h * w)
    
    # One-step reshaping and broadcasting
    reshaped_mask = jnp.tile(spatial_mask, (num_timesteps, 1, 1))  # (timesteps, h, w)
    reshaped_mask = reshaped_mask.reshape(1, num_points, 1)  # (1, timesteps*h*w, 1)
    reshaped_mask = jnp.broadcast_to(reshaped_mask, (batch_size, num_points, num_channels))  # (batch, points, channels)
    
    #Initial_condition_error = reshaped_mask[:,:h*w,:] * (predictions[:,:h*w,:] - targets[:,:h*w,:])**2

    return jnp.mean(  reshaped_mask * (predictions - targets)**2)


def count_params(param_tree):
    # jax.tree_leaves walks the pytree and returns a flat list of all array leaves
    leaves = jax.tree_util.tree_leaves(param_tree)
    # each leaf is an array; .size is the total number of elements
    return sum(leaf.size for leaf in leaves)


def train_model_with_logging(train_data, test_data, model, key, mask, p=128,
    num_epochs=10000, batch_size=8, learning_rate=1e-3,log_interval=1):

    start_time = time.time()
   
    setup_logging()
    state = create_train_state(model, key, learning_rate)

    print('model paramters is: ', count_params(state.params))
    
    # Lists to store losses
    train_losses = []
    test_losses = []
    test_sample = (
    test_data[0],  # All branch inputs
    test_data[1],  # All trunk points (no subsampling)
    test_data[2]   # All corresponding targets
    )
    
    test_loss = eval_step(state, test_sample, mask)
    best_test_loss = test_loss
    
    logging.info(f"Initial test loss: {test_loss:.6f}")
    print(f"Initial test loss: {test_loss:.6f}")
    
    num_train_samples = train_data[0].shape[0]
    num_batches = int(np.ceil(num_train_samples / batch_size))
    print(f"Training on {num_train_samples} samples with {num_batches} batches per epoch")
    
    
    for epoch in range(num_epochs):
        key, shuffle_key = jax.random.split(key)
        indices = jax.random.permutation(shuffle_key, num_train_samples)
        
        epoch_loss = 0.0
        for i in range(0, num_train_samples, batch_size):
            
            batch_indices = indices[i:i+batch_size]
            batch = (train_data[0][batch_indices],
                train_data[1],
                train_data[2][batch_indices])
            
            train_loss, state = train_step(state, batch, mask)
            epoch_loss += train_loss * len(batch_indices)
        
        epoch_loss /= num_train_samples
        
        if epoch % log_interval == 0:
            test_loss = eval_step(state, test_sample, mask)
            train_losses.append(float(train_loss))
            test_losses.append(float(test_loss))
            
            # Log losses
            if epoch % 10 == 0:
            
                log_message = f"Epoch {epoch}: Train loss = {float(train_loss):.6f}, Test loss = {float(test_loss):.6f}"
                logging.info(log_message)
                print(log_message)
        

            # --- EARLY STOPPING CHECK ---
            stop_threshold = 6e-5
            if test_loss < stop_threshold:
                logging.info(f"Stopping early at epoch {epoch} since test loss {float(test_loss):.6f} < {stop_threshold:.1e}")
                print(f"Early stopping: test loss {float(test_loss):.6f} < {stop_threshold:.1e}")
                break

            if test_loss < best_test_loss:
                best_test_loss = test_loss
                logging.info(f"New best test loss: {float(best_test_loss):.6f}")
                best_state = state
    
    
    end_time = time.time()


    save_loss_plot(train_losses, test_losses, p)
    total_time = end_time - start_time
    
    logging.info(f"Training completed. Best test loss: {float(best_test_loss):.6f}")
    print(f"Training completed. Total time for training: {float(total_time):.6f} , Best test loss: {float(best_test_loss):.6f}")
    
    return best_state


def deeponet_main_with_models(data_path, p_values, save_dir=None):
    if save_dir and not os.path.exists(save_dir):
        os.makedirs(save_dir)
    setup_logging()

    num_train = 900
    num_test = 100
    batch_size = 128  # Small batch size to reduce memory usage #change
    epochs = 150000
    spatial_subsample_factor = 1
    timestep_subsample_factor = 1  

    print("Loading data for DeepONet...")
    train_data, test_data, mask = prepare_data(
        data_path, 
        num_train=num_train, 
        num_test=num_test, 
        subsample_factor=spatial_subsample_factor,
        timestep_factor=timestep_subsample_factor, normalize=True)

    for p in p_values:
        print(f"\nTraining DeepONet with p: {p}")
        
        # Initialize model and key
        key = jax.random.PRNGKey(0)
        model = create_deeponet_model(key, p=p)
        
        # Train with visualization and logging
        trained_state = train_model_with_logging( train_data,  test_data,  model, key, mask, p=p,
            num_epochs=epochs, batch_size=batch_size, learning_rate=5e-4, log_interval=1)
        
        plot_test_results(trained_state, model, test_data, mask, num_samples=10)

        test_sample_mse_and_plot(trained_state, model, test_data, mask)

        logging.info(f"Finished training DeepONet with p={p}")
        print(f"Finished training DeepONet with p={p}")
        
        if save_dir:
            model_path = os.path.join(save_dir, f'deeponet_p_{p}_t{timestep_subsample_factor}.npy')
            with open(model_path, 'wb') as f:
                np.save(f, {'params': trained_state.params})

if __name__ == "__main__":
    data_path = '../../../data/dataset1/processed_1000simulation_data_structured_128pixels.npz'
    p_values = [5120]  # Similar to width in FNO. #change 5120 = 2.5*2048
    save_dir = './results_deeponet'
    deeponet_main_with_models(data_path, p_values, save_dir)


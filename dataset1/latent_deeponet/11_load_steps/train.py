import jax
import jax.numpy as jnp
from flax import linen as nn
from flax.training import train_state  
import optax
from typing import Sequence
import numpy as np
import os
import matplotlib.pyplot as plt
from datetime import datetime
import logging
import time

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



def setup_logging():
    """Set up logging directory and configuration"""
    if not os.path.exists('plots_deeponet'):
        os.makedirs('plots_deeponet')

    logging.basicConfig( filename='logs_deeponet.txt', level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')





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








def plot_test_results(state, model, test_data, mask, num_samples=5):
   
    branch_test, trunk_inputs, phase_test = test_data
    print(" branch_test.shape[0]",  branch_test.shape[0])
    num_samples = num_samples
    branch_subset = branch_test[:num_samples]
    predictions = state.apply_fn({'params': state.params}, branch_subset, trunk_inputs )
    latent_dim = 256
     # Simplified mask reshaping
    batch_size, num_points, latent_dim, num_channels = predictions.shape
    _, _, h, w, _ = mask.shape
    
    # Create the mask directly in the right shape
    # Extract the spatial mask and repeat for all timesteps and channels
    spatial_mask = mask[0, 0, :, :, 0]  # (h, w)
    num_timesteps = num_points // (h * w)
    
    # # One-step reshaping and broadcasting
    # reshaped_mask = jnp.tile(spatial_mask, (num_timesteps, 1, 1))  # (timesteps, h, w)
    # reshaped_mask = reshaped_mask.reshape(1, num_points, 1)  # (1, timesteps*h*w, 1)
    # reshaped_mask = jnp.broadcast_to(reshaped_mask, (batch_size, num_points, num_channels))  # (batch, points, channels)
    

    predictions = predictions #* reshaped_mask

    unique_t = np.unique(trunk_inputs[:, 0])
    num_timesteps = len(unique_t)
    
    spatial_size = int(np.sqrt(len(trunk_inputs) / num_timesteps))
    
    latent_dim = 256
    # Reshape predictions and ground truth
    predictions_reshaped = predictions.reshape(num_samples, num_timesteps, latent_dim, 2)
    ground_truth_reshaped = phase_test[:num_samples].reshape(num_samples, num_timesteps, latent_dim, 2)
    
    # Create time and spatial grids for visualization
    x = np.linspace(-1, 1, spatial_size)
    y = np.linspace(-1, 1, spatial_size)
    
    # Plot results for each sample
    for i in range(num_samples):
        plt.figure(figsize=(15, 25))
        
        timesteps_to_plot = np.linspace(0, num_timesteps-1, min(num_timesteps, 5), dtype=int)
        
        for t_idx, t in enumerate(timesteps_to_plot):
            # Calculate magnitude of vectors (phase field)
            true_mag = np.sqrt(np.sum(ground_truth_reshaped[i, t, :, :]**2, axis=-1))
            pred_mag = np.sqrt(np.sum(predictions_reshaped[i, t, :, :]**2, axis=-1))
            error = np.abs(true_mag - pred_mag)
            
            # Set common color scale
            vmin = min(np.min(true_mag), np.min(pred_mag))
            vmax = max(np.max(true_mag), np.max(pred_mag))
            
            # Plot ground truth, prediction, and error
            for idx, (data, title) in enumerate([
                (true_mag, "Ground Truth"), 
                (pred_mag, "Prediction"), 
                (error, "Error")
            ]):
                plt.subplot(len(timesteps_to_plot), 3, 3*t_idx + idx + 1)
                ax = plt.gca()
                
                # Set background color for phase field
                ax.set_facecolor('navy')
                
                # Plot the data
                im = plt.imshow(data.T, origin='lower', 
                           extent=[-1.1, 1.1, -1.1, 1.1],
                           cmap="seismic",
                           vmin=vmin if idx < 2 else None,
                           vmax=vmax if idx < 2 else None)
                
                plt.colorbar(im, label="Magnitude")
                plt.title(f"Phase - {title} - Sample {i+1}, t={unique_t[t]:.2f}")
                plt.xlabel("x")
                plt.ylabel("y")
                ax.set_aspect('equal')
        
        plt.tight_layout()
        plt.savefig(f'plots_deeponet/sample_{i+1}_phase.png', dpi=300, bbox_inches='tight')
        plt.close()


import flax.linen as nn
import jax.nn.initializers as init

class DenseNet(nn.Module):
    layersizes: Sequence[int]
    activation: callable = nn.silu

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
    def __call__(self, x):
        # We're receiving a flattened input
        batch_size = x.shape[0]
        # Reshape input from (batch, pixels*features) to (batch, height, width, features)
        # Assuming the input is a flattened 64x64 grid with 4 features per pixel
        x = x.reshape(batch_size, 128, 128, 4)  # Reshape to structured grid format
        
        # CNN layers
        x = nn.Conv(features=32, kernel_size=(3, 3), strides=(1, 1), padding='SAME')(x)
        x = nn.silu(x)
        x = nn.Conv(features=64, kernel_size=(3, 3), strides=(2, 2), padding='SAME')(x)
        x = nn.silu(x)
        x = nn.Conv(features=128, kernel_size=(3, 3), strides=(2, 2), padding='SAME')(x)
        x = nn.silu(x)
        x = nn.Conv(features=256, kernel_size=(3, 3), strides=(2, 2), padding='SAME')(x)
        x = nn.silu(x)
        
        # Global average pooling
        x = jnp.mean(x, axis=(1, 2))
        
        # Final dense layers to get to output size
        x = nn.Dense(features=512)(x)
        x = nn.silu(x)
        
        # IMPORTANT: Output p dimensions to match the original DeepONet architecture
        # The DeepONet class will reshape this to (batch, 2, p//2)
        x = nn.Dense(features=self.final_dim)(x)
        
        return x


def prepare_data(data_path, num_train=370, num_test=70, normalize=True):
    
    subsample_factor = 1
    timestep_factor = 4
    
    
    data_path = '../../../data/dataset1/processed_1000simulation_data_structured_128pixels.npz'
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
    trunk_inputs = np.stack([t.flatten()], axis=-1)
    
    # Split data into training and testing sets
    branch_train = branch_inputs_reshaped[:num_train]
    branch_test = branch_inputs_reshaped[num_train:num_train + num_test]
    
    # Reshape phase_field targets to match the spatiotemporal points
    num_points = trunk_inputs.shape[0]
    # phase_train = phase_field[:num_train].reshape(num_train, num_points, -1)
    # phase_test = phase_field[num_train:num_train + num_test].reshape(num_test, num_points, -1)


    phase_train = np.load('encoder/encoded_train_3.npy') #900, latent_dim, 11, 2
    phase_test = np.load('encoder/encoded_test_3.npy') #100, latent_dim, 11, 2

    phase_train = np.swapaxes(phase_train, 1, 2)

    phase_test = np.swapaxes(phase_test, 1, 2)
    
    print('branch_train.shape', branch_train.shape)
    print('trunk_input.shape', trunk_inputs.shape)
    print('phase_train.shape: ', phase_train.shape)

    return (branch_train, trunk_inputs, phase_train), (branch_test, trunk_inputs, phase_test) , mask_expanded_train




# We also need to update the DeepONet model to handle this shape
class DeepONet(nn.Module):
    branch_net: nn.Module
    trunk_net: nn.Module
    output_channels: int = 2  # For phase field x and y components

    @nn.compact
    def __call__(self, branch_inputs, trunk_inputs):
       
        batch_size, num_pixels, num_features = branch_inputs.shape
        print('branch_inputs.shape', branch_inputs.shape)
        branch_inputs_flat = branch_inputs.reshape(batch_size, -1) 

        # Process with branch and trunk networks
        branch_outputs = self.branch_net(branch_inputs_flat)  # (batch, p)
        trunk_outputs = self.trunk_net(trunk_inputs)          # (neval, p)

        latent_dim = 256
        p = branch_outputs.shape[-1] // (latent_dim *2)  # p value from the last layer
        
        branch_outputs = branch_outputs.reshape(batch_size, p, latent_dim, 2)  # (batch_size, latent_dim, p, 2)
        trunk_outputs = trunk_outputs.reshape(trunk_inputs.shape[0], p, latent_dim, 2)  # (x_num, latent_dim, p, 2)
        print('here is trunk_inputs.shape[0]', trunk_inputs.shape[0])

        results = jnp.einsum('bpli,xpli->bxli', branch_outputs, trunk_outputs)  # (batch_size, x_num, latent_dim, 2)
        return results


def create_train_state(model, key, learning_rate):
    
    branch_sample = jnp.ones((1, 128*128, 4))  # (batch, pixels, features) small sample
    trunk_sample = jnp.ones((1, 1))      # (points, coordinates)
    
    # Initialize model with dummy inputs
    variables = model.init(key, branch_sample, trunk_sample)
    
    # Create optimizer
    scheduler = optax.cosine_decay_schedule(init_value=learning_rate, decay_steps=1000, alpha=0.3)
    tx = optax.adam(scheduler)
    
    # Create and return training state
    return train_state.TrainState.create(apply_fn=model.apply, params=variables['params'], tx=tx)


def create_deeponet_model(key, p=128):
    input_size = 128*128*4  # 4096 pixels (64x64) * 4 features
    
    branch_net = CNNBranchNet(final_dim=p)
    
    # Trunk network remains the same
    trunk_net = DenseNet(layersizes=[1, 256, 512, 512, p], activation=nn.silu)
    return DeepONet(branch_net, trunk_net, output_channels=2)

@jax.jit
def train_step(state, batch, mask):

    branch_inputs, trunk_inputs, targets = batch

    
    def loss_fn(params):
        predictions = state.apply_fn( {'params': params}, branch_inputs, trunk_inputs)
        latent_dim = 256
         # Simplified mask reshaping
        batch_size, num_points, latent_dim, num_channels = predictions.shape
        _, _, h, w, _ = mask.shape
        
        # Create the mask directly in the right shape
        # Extract the spatial mask and repeat for all timesteps and channels
        spatial_mask = mask[0, 0, :, :, 0]  # (h, w)
        num_timesteps = num_points // (h * w)
        
        # One-step reshaping and broadcasting
        # reshaped_mask = jnp.tile(spatial_mask, (num_timesteps, 1, 1))  # (timesteps, h, w)
        # reshaped_mask = reshaped_mask.reshape(1, num_points, 1)  # (1, timesteps*h*w, 1)
        # reshaped_mask = jnp.broadcast_to(reshaped_mask, (batch_size, num_points, num_channels))  # (batch, points, channels)

        #Initial_condition_error = jnp.mean ( (predictions[:,:h*w,:] - targets[:,:h*w,:])**2 )
        mse_error = jnp.mean ( (predictions - targets)**2)
        
        
        return mse_error #1000*Initial_condition_error + mse_error
    
    loss, grads = jax.value_and_grad(loss_fn)(state.params)
    state = state.apply_gradients(grads=grads)
    
    return loss, state


@jax.jit
def eval_step(state, data, mask):
    """Evaluate the model on a test sample to avoid memory issues"""
    branch_inputs, trunk_inputs, targets = data
    
    predictions = state.apply_fn( {'params': state.params}, branch_inputs, trunk_inputs)


    latent_dim = 256
     # Simplified mask reshaping
    batch_size, num_points, latent_dim, num_channels = predictions.shape
    print('here is predic', predictions.shape)
    print('here is targets',targets.shape)

    return jnp.mean(  (predictions - targets)**2)

# Memory-efficient training with sampling
def train_model_with_logging(train_data, test_data, model, key, mask, p=128,
    num_epochs=10000, batch_size=8, learning_rate=1e-3,log_interval=1):
   
    start_time = time.time()

    setup_logging()
    state = create_train_state(model, key, learning_rate)
    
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
        

            # EARLY STOPPING
            if test_loss < 45 *1e-5:
                print(f"→ Early stopping at epoch {epoch+1}: test MSE = {test_loss:.2e} < 1.5e-5")
                break

            if test_loss < best_test_loss:
                best_test_loss = test_loss
                logging.info(f"New best test loss: {float(best_test_loss):.6f}")
                best_state = state
    
    save_loss_plot(train_losses, test_losses, p)
    
    logging.info(f"Training completed. Best test loss: {float(best_test_loss):.6f}")
    
    end_time = time.time()
    total_time = end_time - start_time
    print(f"Training completed. Best test loss: {float(best_test_loss):.6f}")
    print('Total training time is: ', total_time)
    return best_state




def save_predicted_encodings(state, model, test_data, save_path):
    """
    Generate predictions for all test samples and save them in the format (num_test, 11, 128, 2)
    
    Args:
        state: Training state with parameters
        model: The DeepONet model
        test_data: Tuple of (branch_test, trunk_inputs, phase_test)
        save_path: Path to save the predictions
    """
    branch_test, trunk_inputs, _ = test_data
    num_test = branch_test.shape[0]
    latent_dim = 256
    
    # Generate predictions for all test samples
    predictions = state.apply_fn({'params': state.params}, branch_test, trunk_inputs)
    
    # Predictions shape is currently (batch_size, num_timesteps, latent_dim, 2)
    # Reshape to (num_test, 11, 128, 2)
    predictions_reshaped = predictions.reshape(num_test, 11, latent_dim, 2)
    
    # Convert from JAX array to NumPy array
    predictions_np = np.array(predictions_reshaped)
    
    # Save to .npy file
    np.save(save_path, predictions_np)
    print(f"Saved predictions with shape {predictions_np.shape} to {save_path}")    


def deeponet_main_with_models(data_path, p_values, save_dir=None):
    if save_dir and not os.path.exists(save_dir):
        os.makedirs(save_dir)
    setup_logging()

    num_train = 900
    num_test = 100
    batch_size = 64  # Small batch size to reduce memory usage
    epochs = 100000

    print("Loading data for DeepONet...")
    train_data, test_data, mask = prepare_data(
        data_path,
        num_train=num_train, 
        num_test=num_test, normalize=True)

    for p in p_values:
        print(f"\nTraining DeepONet with p: {p}")
        
        # Initialize model and key
        key = jax.random.PRNGKey(0)
        model = create_deeponet_model(key, p=p)
        
        # Train with visualization and logging
        trained_state = train_model_with_logging( train_data,  test_data,  model, key, mask, p=p,
            num_epochs=epochs, batch_size=batch_size, learning_rate=5e-4, log_interval=1)
        
        #plot_test_results(trained_state, model, test_data, mask, num_samples=10)
        
        # Save predictions in the desired format
        predictions_path = os.path.join(save_dir, f'predicted_encodings_p_{p}.npy')
        save_predicted_encodings(trained_state, model, test_data, predictions_path)
        

        
        logging.info(f"Finished training DeepONet with p={p}")
        print(f"Finished training DeepONet with p={p}")
        
        if save_dir:
            model_path = os.path.join(save_dir, f'deeponet_p_{p}.npy')
            with open(model_path, 'wb') as f:
                np.save(f, {'params': trained_state.params})

if __name__ == "__main__":
    
    data_path = '../../../data/dataset1/processed_1000simulation_data_structured_128pixels.npz'
    
    p_values = [12800]  # Similar to width in FNO #p_value / (2*128)  
    save_dir = './results_deeponet'
    deeponet_main_with_models(data_path, p_values, save_dir)

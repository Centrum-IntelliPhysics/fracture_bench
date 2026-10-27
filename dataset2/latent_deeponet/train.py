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


b_c = 2 # branch_channel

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
    



def test_sample_mse_and_plot(state, model, test_data):  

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

    # Calculate MSE for each sample (works for both 2D latent and 3D spatial predictions)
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


def plot_test_results(state, model, test_data,  num_samples = 5):
   
    branch_test, trunk_inputs, phase_test = test_data
    num_samples = 400

    branch_subset = branch_test[:num_samples]
    predictions = state.apply_fn({'params': state.params}, branch_subset, trunk_inputs, 
        train=False,  # Disable dropout for inference
        rngs={'dropout': jax.random.PRNGKey(0)} )

    # predictions are latent-space (2D): skip spatial plotting
    if predictions.ndim == 2:
        print("Latent-space predictions — spatial plot skipped.")
        return

    batch_size, num_points, num_channels = predictions.shape
    
    spatial_size = 128 #int(np.sqrt(len(trunk_inputs) / num_timesteps))
    
    num_timesteps = 1

    # Reshape predictions and ground truth
    branch_reshaped = branch_subset.reshape(num_samples, spatial_size, 2*spatial_size, b_c)
    

    predictions_reshaped = predictions.reshape(num_samples,spatial_size, 2*spatial_size, 1)
    ground_truth_reshaped = phase_test[:num_samples].reshape(num_samples, spatial_size, 2*spatial_size, 1)
    
    outdir = "plots_deeponet"
    os.makedirs(outdir, exist_ok=True)

    
    sample_idx = [80, 149, 257, 355,\
    46, 112, 220, 318]                            #sample ID
    sample_idx = jnp.array(sample_idx, dtype=jnp.int32) - 1     #PYTHON indexing


    # Plot results for each sample
    for i in sample_idx:
        
        # Calculate magnitude of vectors (phase field)
        input_e = np.sqrt(np.sum(branch_reshaped[i, :, :, 1:2]**2, axis=-1))
        input_mag = np.sqrt(np.sum(branch_reshaped[i, :, :, :1]**2, axis=-1))
        true_mag = np.sqrt(np.sum(ground_truth_reshaped[i, :, :, :]**2, axis=-1))
        pred_mag = np.sqrt(np.sum(predictions_reshaped[i, :, :, :]**2, axis=-1))
        error = np.abs(true_mag - pred_mag)

        input_e = input_e.T
        input_mag = input_mag.T
        img_true = true_mag.T       # (Ny, Nx)
        img_pred = pred_mag.T
        img_err  = error.T
        
        imgs = [input_e, input_mag, true_mag, pred_mag, error]
        
        titles = ["Input E", "Input Phase","True","Prediction", "Abs Error" ]

        fig, axes = plt.subplots(1, 5, figsize=(18, 5))
        plt.subplots_adjust(wspace=0.1, bottom=0.1)
       

        im0 = axes[0].imshow(input_e, extent=[0,4,0,8], origin="lower", cmap="cividis")
        axes[0].axis("off")
        axes[0].set_title(titles[0], fontsize=28)
        cbar0 = fig.colorbar( im0, ax=axes[0], orientation="vertical", fraction=0.1, pad=0.01 )

        im1 = axes[1].imshow(input_mag, extent=[0,4,0,8], origin="lower", vmin=0, vmax=1, cmap="seismic")
        axes[1].axis("off")
        axes[1].set_title(titles[1], fontsize=28)
        cbar1 = fig.colorbar( im1, ax=axes[1], orientation="vertical", fraction=0.1, pad=0.01 )

        im2 = axes[2].imshow(img_true, extent=[0,4,0,8], origin="lower", vmin=0, vmax=1, cmap="seismic")
        axes[2].axis("off")
        axes[2].set_title(titles[2], fontsize=28)
        cbar2 = fig.colorbar( im2, ax=axes[2], orientation="vertical", fraction=0.1, pad=0.01 )
   

        im3 = axes[3].imshow(img_pred, extent=[0,4,0,8], origin="lower", vmin=0, vmax=1, cmap="seismic")
        axes[3].axis("off")
        axes[3].set_title(titles[3], fontsize=28)
        cbar3 = fig.colorbar( im3, ax=axes[3], orientation="vertical", fraction=0.1, pad=0.01 )
   

        im4 = axes[4].imshow(img_err , extent=[0,4,0,8], origin="lower", vmin=0, vmax=0.5, cmap="Oranges")
        axes[4].axis("off")
        axes[4].set_title(titles[4], fontsize=28)
        cbar4 = fig.colorbar( im4, ax=axes[4], orientation="vertical", fraction=0.1, pad=0.01 )
        

        # *** NEW: annotate max abs error ***
        max_err = error.max()
        axes[3].text( 0.5, -0.08,  f"max |error| = {max_err:.2f}", transform=axes[3].transAxes,  ha='center', va='top', fontsize=14  )

        filename = f"DON_PF_sample{i+1}.jpg"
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
            x = nn.Dense( features=size,  kernel_init=init.he_normal(),  bias_init=init.zeros )(x)
            x = self.activation(x)
        x = nn.Dense( features=self.layersizes[-1], kernel_init=init.he_normal(), bias_init=init.zeros)(x)
        return x




class CNNBranchNet(nn.Module):
    final_dim: int  # p

    @nn.compact
    def __call__(self, x, train: bool = True):
        b = x.shape[0]
        x = x.reshape(b, 128, 256, b_c)               # (B, 128, 256, 1)
        
        def res(block_in, out_ch, stride=(1, 1)):
            # conv → act → conv, then add shortcut (with 1×1 if shape changed)
            y = nn.Conv(out_ch, (3,3), strides=stride, padding='SAME',
                        kernel_init=init.he_normal(), bias_init=init.zeros)(block_in)
            y = nn.swish(y)
            y = nn.Conv(out_ch, (3,3), strides=(1,1), padding='SAME',
                        kernel_init=init.he_normal(), bias_init=init.zeros)(y)

            shortcut = block_in
            if shortcut.shape != y.shape:
                shortcut = nn.Conv(out_ch, (1,1), strides=stride, padding='SAME',
                                   kernel_init=init.he_normal(), bias_init=init.zeros)(shortcut)
            return nn.swish(y + shortcut)
            

        x = res(x,   32, (1,1))  # 128×256
        x = res(x,   64, (1,2))  # 128×128 (halve width)
        x = res(x,  128, (2,2))  # 64×64
        x = res(x,  256, (2,2))  # 32×32


        x = nn.avg_pool(x, window_shape=(8,8), strides=(8,8), padding='VALID')  # (B, 4, 4, 256)
        x = x.reshape(b, -1)  # 4*4*256 = 4096

        x = nn.Dense(512)(x); x = nn.gelu(x)
        x = nn.Dropout(0.05, deterministic=not train)(x)
        x = nn.Dense(512)(x); x = nn.gelu(x)
        x = nn.Dense(self.final_dim)(x)               # -> (B, p)
        return x







def _minmax_norm(x):
    x_min = x.min()
    x_max = x.max()
    return (x - x_min) / (x_max - x_min)

def prepare_data(train_path1, train_path2, train_path3, train_path4,
                          test_path1,  test_path2,  test_path3,  test_path4,
                          num_train=3600, num_test=400):
    # load & concat (train)
    tr = [np.load(p) for p in [train_path1, train_path2, train_path3, train_path4]]
    phase_tr = np.concatenate([d['phase_field'] for d in tr], axis=0)  # (Ntr, T, H, W, 1)
    e_tr     = np.concatenate([d['e_field']     for d in tr], axis=0)  # (Ntr, H, W, 1)

    # load & concat (test)
    te = [np.load(p) for p in [test_path1, test_path2, test_path3, test_path4]]
    phase_te = np.concatenate([d['phase_field'] for d in te], axis=0)  # (Nte, T, H, W, 1)
    e_te     = np.concatenate([d['e_field']     for d in te], axis=0)  # (Nte, H, W, 1)

    # features
    init_phase_tr = phase_tr[:, 0, ...]          # (Ntr, H, W, 1)
    init_phase_te = phase_te[:, 0, ...]          # (Nte, H, W, 1)
    e0_tr = _minmax_norm(e_tr[:, ...])        # (Ntr, H, W, 1)
    e0_te = _minmax_norm(e_te[:, ...])        # (Nte, H, W, 1)
    y_tr  = phase_tr[:, -1, ...]                 # (Ntr, H, W, 1)
    y_te  = phase_te[:, -1, ...]                 # (Nte, H, W, 1)

    # flatten spatial
    Ntr, H, W, _ = init_phase_tr.shape
    Nte = init_phase_te.shape[0]
    P = H * W


    print('init_phase_tr.shape: ', init_phase_tr.shape)
    print('e0_tr.shape: ', e0_tr.shape)

    branch_tr = np.concatenate([init_phase_tr, e0_tr], axis=-1).reshape(Ntr, P, 2)
    branch_te = np.concatenate([init_phase_te, e0_te], axis=-1).reshape(Nte, P, 2)
    target_tr = y_tr.reshape(Ntr, P, 1)
    target_te = y_te.reshape(Nte, P, 1)

    # trunk (fixed grid like FNO)
    x = np.linspace(0.0, 4.0, H)
    y = np.linspace(0.0, 8.0, W)
    xx, yy = np.meshgrid(x, y, indexing='ij')
    trunk_inputs = np.stack([xx.reshape(-1), yy.reshape(-1)], axis=-1)  # (P, 2)

    # slice in original order
    _enc_dir = 'encoder/Latent-operator_results/seed=0/Autoencoder_MLP'
    branch_train = branch_tr[:num_train]
    phase_train  = np.load(os.path.join(_enc_dir, 'encoded_train.npy'))[:,:,0]
    branch_test  = branch_te[:num_test]
    phase_test   = np.load(os.path.join(_enc_dir, 'encoded_test.npy'))[:,:,0]


    print('phase train shape: ', phase_train.shape)
    print('phase test shape: ', phase_test.shape)
    return (branch_train, trunk_inputs, phase_train), (branch_test, trunk_inputs, phase_test)




# We also need to update the DeepONet model to handle this shape
class DeepONet(nn.Module):
    branch_net: nn.Module
    trunk_net: nn.Module
    output_channels: int = 1  # For phase field x and y components #DATA2

    @nn.compact
    def __call__(self, branch_inputs, trunk_inputs, train: bool = True):
       
        
        batch_size, num_pixels, num_features = branch_inputs.shape #(900, 32768, 1)
        branch_inputs_flat = branch_inputs.reshape(batch_size, -1) 

        
        # Process with branch and trunk networks
        branch_outputs = self.branch_net(branch_inputs_flat, train = train)  # (batch, p)
        # trunk_outputs = self.trunk_net(trunk_inputs)          # (neval, p)

        # p = branch_outputs.shape[-1] # data1 // 2  # p value from the last layer

        # branch_outputs = branch_outputs.reshape(batch_size, 1, p) #data1  # (batch_size, 2, p)
        # trunk_outputs = trunk_outputs.reshape(trunk_inputs.shape[0], 1, p)  #data1 # (x_num, 2, p)

        # results = jnp.einsum('bip,xip->bxi', branch_outputs, trunk_outputs)  # (batch_size, x_num, 2)
        
        return branch_outputs


def create_train_state(model, key, learning_rate):
    
    branch_sample = jnp.ones((1, 128*128*2, b_c)) #data2  # (batch, pixels, features) small sample
    trunk_sample = jnp.ones((1, 2))      # (points, coordinates) #change
    
    # Initialize model with dummy inputs
    variables = model.init({'params': key, 'dropout': jax.random.PRNGKey(1)}, branch_sample, trunk_sample, train = True)
    
    
    # Create optimizer
    scheduler = optax.cosine_decay_schedule(init_value=learning_rate, decay_steps=10000, alpha=0.1) #changed
    tx = optax.adam(scheduler)
    
    # Create and return training state
    return train_state.TrainState.create(apply_fn=model.apply, params=variables['params'], tx=tx)


def create_deeponet_model(key, p=128):
    input_size = 128*128*2*b_c #data2  # 4096 pixels (64x64) * 4 features
    
    branch_net = CNNBranchNet(final_dim=p)
    
    # Trunk network remains the same
    trunk_net = DenseNet(layersizes=[256, 512, 512, p], activation=nn.gelu) #data2
    return DeepONet(branch_net, trunk_net, output_channels=1)


@jax.jit
def train_step(state, batch):
    branch_inputs, trunk_inputs, targets = batch

    def loss_fn(params):
        preds = state.apply_fn({'params': params}, branch_inputs, trunk_inputs,
                               train=True, rngs={'dropout': jax.random.PRNGKey(0)})
        #weights = 1.0 + 5 * (targets > 0.5)
        mae = jnp.mean(jnp.abs(preds - targets))     # train loss (as before)
        mse = jnp.mean((preds - targets) ** 2)                 # plain MSE for logging
        return mae, {'mse': mse, 'mae': mae}

    (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
    state = state.apply_gradients(grads=grads)
    return loss, aux, state



@jax.jit
def eval_step(state, data):
    branch_inputs, trunk_inputs, targets = data
    preds = state.apply_fn({'params': state.params}, branch_inputs, trunk_inputs,
                           train=False, rngs={'dropout': jax.random.PRNGKey(0)})
    #weights = 1.0 + 5 * (targets > 0.5)
    
    print('preds shape: ', preds.shape)
    print('targets shape: ', targets.shape)
    mae = jnp.mean( jnp.abs(preds - targets))  # keep MAE for early stop
    mse = jnp.mean((preds - targets) ** 2)              # plain MSE for logging
    return mae, mse



def count_params(param_tree):
    # jax.tree_leaves walks the pytree and returns a flat list of all array leaves
    leaves = jax.tree_util.tree_leaves(param_tree)
    # each leaf is an array; .size is the total number of elements
    return sum(leaf.size for leaf in leaves)


def train_model_with_logging(train_data, test_data, model, key,  p=128,
    num_epochs=10000, batch_size=8, learning_rate=3e-3,log_interval=1):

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
    
    test_loss, test_mse = eval_step(state, test_sample)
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
        epoch_mse_sum = 0.0
        for i in range(0, num_train_samples, batch_size):
            
            batch_indices = indices[i:i+batch_size]
            batch = (train_data[0][batch_indices],
                train_data[1],
                train_data[2][batch_indices])
            
            
            train_loss, aux, state = train_step(state, batch)
            epoch_loss += train_loss * len(batch_indices)
            epoch_mse_sum += float(aux['mse']) * len(batch_indices)
        
        epoch_loss = epoch_loss/num_train_samples
        epoch_mse   = epoch_mse_sum / num_train_samples
        
        if epoch % log_interval == 0:
            test_mae, test_mse = eval_step(state, test_sample)
            train_losses.append(float(epoch_mse))
            test_losses.append(float(test_mse))
            
            # Log losses
            if epoch % 10 == 0:
            
                log_message = f"Epoch {epoch}: Train loss = {float(epoch_mse):.6f}, Test loss = {float(test_mse):.6f}"
                logging.info(log_message)
                print(log_message)
        

            # --- EARLY STOPPING CHECK ---
            stop_threshold = 6e-10
            if test_loss < stop_threshold:
                logging.info(f"Stopping early at epoch {epoch} since test loss {float(test_loss):.6f} < {stop_threshold:.1e}")
                print(f"Early stopping: test loss {float(test_loss):.6f} < {stop_threshold:.1e}")
                break

            best_state = state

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


def deeponet_main_with_models(train_path1, train_path2, train_path3, train_path4,\
test_path1, test_path2, test_path3, test_path4, p_values, save_dir=None):
    if save_dir and not os.path.exists(save_dir):
        os.makedirs(save_dir)
    setup_logging()

    num_train = 3600
    num_test = 400
    batch_size = 128  # Small batch size to reduce memory usage
    epochs = 20000

    print("Loading data for DeepONet...")
    train_data, test_data = prepare_data(
        train_path1, train_path2, train_path3, train_path4,\
        test_path1, test_path2, test_path3, test_path4,\
        num_train=num_train, 
        num_test=num_test)

    for p in p_values:
        print(f"\nTraining DeepONet with p: {p}")
        
        # Initialize model and key
        key = jax.random.PRNGKey(0)
        model = create_deeponet_model(key, p=p)
        
        # Train with visualization and logging
        trained_state = train_model_with_logging( train_data,  test_data,  model, key, p=p,
            num_epochs=epochs, batch_size=batch_size, learning_rate=1e-3, log_interval=1) #data2

        # Save weights immediately after training (before any plotting)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            model_path = os.path.join(save_dir, f'deeponet_p_{p}.npy')
            with open(model_path, 'wb') as f:
                np.save(f, {'params': trained_state.params})
            print(f"Model weights saved to {model_path}")

        plot_test_results(trained_state, model, test_data,  num_samples=10)

        test_sample_mse_and_plot(trained_state, model, test_data)

        logging.info(f"Finished training DeepONet with p={p}")
        print(f"Finished training DeepONet with p={p}")

if __name__ == "__main__":
    
    
    _data_dir = '../../data/dataset2'
    train_path1 = os.path.join(_data_dir, 'train_case1.npz')
    train_path2 = os.path.join(_data_dir, 'train_case2.npz')
    train_path3 = os.path.join(_data_dir, 'train_case3.npz')
    train_path4 = os.path.join(_data_dir, 'train_case4.npz')

    test_path1 = os.path.join(_data_dir, 'test_case1.npz')
    test_path2 = os.path.join(_data_dir, 'test_case2.npz')
    test_path3 = os.path.join(_data_dir, 'test_case3.npz')
    test_path4 = os.path.join(_data_dir, 'test_case4.npz')
    
    p_values = [1024] #[2*2048*4]  # data2  Similar to width in FNO. #change
    save_dir = './results_deeponet'
    deeponet_main_with_models(train_path1, train_path2, train_path3, train_path4,\
    test_path1, test_path2, test_path3, test_path4, p_values, save_dir)
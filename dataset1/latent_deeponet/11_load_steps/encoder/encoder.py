import jax  
import jax.numpy as jnp
from jax import random
import flax.linen as nn
import math
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn import metrics
import argparse
import os
import time 
from termcolor import colored
from scipy.io import loadmat
import sys
sys.path.append("..")
from networks import *
import matplotlib
import matplotlib.pyplot as plt
import optax
import pickle
import numpy as np  
import jax.nn as jnn


plt.rcParams.update({'font.size': 9})
import seaborn as sns
sns.set_style("white")
sns.set_style("ticks")
import warnings
warnings.filterwarnings("ignore")
cluster = False
save = True


if cluster == True:
    parser = argparse.ArgumentParser()
    parser.add_argument('-seed', dest='seed', type=int, default=0, help='Seed number.')
    args = parser.parse_args()
    for arg in vars(args):
        print(f'{arg}: {getattr(args, arg)}')

    seed = args.seed
    
if cluster == False:
    seed = 0 # Seed number.

if save == True:
    resultdir = os.path.join(os.getcwd(), 'Latent-operator_results', 'seed='+str(seed), 'Autoencoder_MLP') 
    if not os.path.exists(resultdir):
        os.makedirs(resultdir)

if save == True and cluster == True:
    orig_stdout = sys.stdout
    q = open(os.path.join(resultdir, 'output-'+'seed='+str(seed)+'.txt'), 'w')
    sys.stdout = q
    print ("------START------")

print('seed = '+str(seed))

key = random.PRNGKey(seed)

np.random.seed(seed)
key = random.PRNGKey(seed)

device = jax.devices()[0]
print(device)

file_path = '../../../../data/dataset1/processed_1000simulation_data_structured_128pixels.npz'
data = np.load(file_path)
coordinates = np.column_stack((data['grid_x'].flatten(), data['grid_y'].flatten()))

phase_field = np.swapaxes(data['phase_field'].reshape([1028, 44, -1, 2]), 1, 2)

time_factor = 4

phase_field = phase_field[:, :, ::time_factor, :]

train_phase_field = phase_field[:900]
test_phase_field = phase_field[900:1000]

disp_field = np.swapaxes(data['displacement_field'].reshape([1028, 44, -1, 2]), 1, 2)

disp_field = disp_field[:, :, ::time_factor, :]

n_time_steps = int(44 / time_factor)

train_disp_field = disp_field[:900]
test_disp_field = disp_field[900:1000]

outputs_train = jnp.array(train_phase_field)
outputs_test = jnp.array(test_phase_field)

del disp_field
del phase_field

num_locations = coordinates.shape[0] # number of locations
nx1 = 128 
nx2 = 128 

# locations points
locations = jnp.array(coordinates)
del coordinates

x1_locations, x2_locations = locations[:, 0], locations[:, 1]  
print("Shape of locations:", locations.shape) # (nx1*nx2, 2)
print("locations:", locations)

print("Shape of outputs_train:", outputs_train.shape)
print("Shape of outputs_test:", outputs_test.shape)
print('#'*100)


# class Autoencoder_MLP(nn.Module):
#     encoder_net: nn.Module
#     decoder_net: nn.Module
    
#     def __call__(self, x):
#         encoded = self.encoder_net(x)
#         decoded = self.decoder_net(encoded) 
#         return decoded        


class Autoencoder_MLP(nn.Module):
    encoder_net: nn.Module
    decoder_net: nn.Module

    @nn.compact
    def __call__(self, x):
        z = self.encoder_net(x)
        return self.decoder_net(z)

    # simple forward-only method
    def encode(self, x):
        return self.encoder_net(x)

    def decode(self, z):
        return self.decoder_net(z)


def loss_fn(params, data_batch, model):
    outputs = model.apply(params, data_batch)
    loss = jnp.mean((outputs - data_batch) ** 2)
    return loss


def train_autoencoder(model, outputs_train, latent_dim, key, n_epochs=10, resultdir_=None):
    print(colored('LATENT DIMENSION = '+str(latent_dim), 'red'))
    print ("------STARTED-TRAINING------")
    start = time.time()
    
    bs = 128 # Batch size
    # Calculate the number of batches
    num_batches = len(outputs_train) // bs

    #optimizer = optax.adam(learning_rate=3e-3)
    scheduler = optax.exponential_decay(init_value=3e-3, transition_steps=3000, decay_rate=0.95)
    
    tx = optax.chain(
    optax.clip_by_global_norm(1.0),
    optax.scale_by_adam(),
    optax.scale_by_schedule(scheduler),
    optax.scale(-1.0))

    dummy_input = jnp.ones((1, nx1*nx2))
    params = model.init(key, dummy_input)
    opt_state = tx.init(params)
    
    #opt_state = optimizer.init(params)
   
    iteration_list, loss_list, learningrates_list = [], [], []
    iteration = 0
    
    epoch_losses = []

    best_loss = 1e4
    best_model = model
    best_params = params


    #tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(3e-3))
    #opt_state = tx.init(params)


    for epoch in range(n_epochs):

        running_loss = 0.0

        num_samples = len(outputs_train)
        key, subkey = random.split(key)
        indices    = random.permutation(subkey, num_samples)

        outputs_train_shuffled = outputs_train[indices]

        outputs_train_batches = []
        # Split the data into batches
        for i in range(num_batches):
            start_idx = i * bs
            end_idx = (i + 1) * bs
            outputs_train_batches.append(outputs_train_shuffled[start_idx:end_idx])
        # Handle leftover data into the last batch
        if len(outputs_train_shuffled) % bs != 0:
            start_idx = num_batches * bs
            outputs_train_batches.append(outputs_train_shuffled[start_idx:])


        


        for i, outputs_batch in enumerate(outputs_train_batches):
            # Preprocessing data for Autoencoder training
            data_batch = outputs_batch.reshape(-1, nx2*nx1) #(bs*(11)*4 (4=channels), nx2*nx1)
            
            loss = loss_fn(params, data_batch, model)
            running_loss += loss

            
            grad_fn = jax.grad(loss_fn)
            grads = grad_fn(params, data_batch, model)
            updates, opt_state = tx.update(grads, opt_state)
            params = optax.apply_updates(params, updates)


            iteration_list.append(iteration)
            loss_list.append(loss)
            iteration+=1   


        avg_epoch_loss = running_loss / num_batches
        epoch_losses.append(avg_epoch_loss)

        if avg_epoch_loss <= best_loss:
            best_loss = avg_epoch_loss
            best_model = model
            best_params = params

        if epoch % 100 == 0:
            print(f"Epoch {epoch:3d}  —  avg loss = {avg_epoch_loss:.4e}")

    print ("------ENDED-TRAINING------")
    finish = time.time() - start  # time for network to train
    print("Time (sec) to complete:\n" +str(finish)) # time for network to train

    plt.figure()
    plt.plot(range(n_epochs), epoch_losses, label='epoch train loss')
    plt.yscale('log')
    plt.xlabel('Epoch')
    plt.ylabel('Average Training Loss')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(resultdir_, 'epoch_loss_plot.pdf'))
    plt.close()

    # end timer
    
    print('*'*10)
    return best_model, best_params, key


latent_dims = [256] 

# Add this function that's referenced but not defined
def MSE_Loss(outputs, data_test):
    return jnp.mean((outputs - data_test) ** 2)


# Train autoencoders with different latent dimensions and evaluate on test data
best_model = None
best_loss = float('inf')
for latent_dim in latent_dims:
    print(f"TRAINING AUTOENCODER WITH LATENT DIMENSION: {latent_dim}")
    
    input_dim = nx1*nx2

    encoder_net = DenseNet(layersizes=[input_dim] + [1024] + [256]+ [256]+ [latent_dim], activation=jnn.leaky_relu) #nn.LeakyReLU() #nn.Tanh()
    decoder_net = DenseNet(layersizes=[latent_dim] + [256] + [256] + [1024] + [input_dim], activation=jnn.leaky_relu) #nn.LeakyReLU() #nn.Tanh()
    model = Autoencoder_MLP(encoder_net = encoder_net, decoder_net = decoder_net)
    
    if save == True:
        resultdir_ = os.path.join(resultdir, 'latent_dim='+str(latent_dim)) 
        if not os.path.exists(resultdir_):
            os.makedirs(resultdir_)
    
    trained_model, params, key = train_autoencoder(model, outputs_train, latent_dim, key, n_epochs= 10000, resultdir_=resultdir_) #n_epochs= 15000
    
    #state_dict = torch.load('best-pretrained-autoencoder-MLP_modelstatedict_latendim=128.pt')
    #trained_model.load_state_dict(state_dict)
    
    with open(os.path.join(resultdir_,'model_params.pkl'), 'wb') as f:
        pickle.dump(params, f)

    # Evaluate on test data
    data_test = outputs_test.reshape(-1, nx2*nx1) #(test_size*[11]*4, nx2*nx1)
    
    outputs = trained_model.apply(params, data_test)
    loss = MSE_Loss(outputs, data_test)
    print(f"TEST DATA RECONSTRUCTION ERROR FOR LATENT DIMENSION {latent_dim}: {loss:.2e}")
    print('*'*10)

    # Update best model
    if loss < best_loss:
        best_loss = loss
        best_model = trained_model
        best_params = params


encoded_all = np.zeros((100, latent_dim, n_time_steps, 2), dtype=np.float32)

start_time = time.time()

for i in range(outputs_test.shape[0]):

    data_i = outputs_test[i].reshape(-1, nx2*nx1)
    z_i = model.apply(best_params, data_i, method=model.encode)
    
    z_np = np.array(z_i)                                 # (22, latent_dim)
    z_np = z_np.T.reshape(latent_dim, n_time_steps, 2)                  # (latent_dim, 11, 2)
    encoded_all[i] = z_np

finish_time = time.time()
        
total_infer = finish_time - start_time
        
print('time for inference for 100 samples is: ', total_infer )

np.save("encoded_test_3.npy", encoded_all)

encoded_all_train = np.zeros((900, latent_dim, n_time_steps, 2), dtype=np.float32)

for i in range(outputs_train.shape[0]):

    if (i+1) % 1 == 0:
        #print(colored('TEST SAMPLE '+str(i+1), 'red'))
        data_i = outputs_train[i].reshape(-1, nx2*nx1)

        #z_i = best_model.encoder_net.apply(best_params, data_i)
        z_i = model.apply(best_params, data_i, method=model.encode)
        z_np = np.array(z_i)                                 # (22, latent_dim)
        z_np = z_np.T.reshape(latent_dim, n_time_steps, 2)                  # (latent_dim, 11, 2)
        encoded_all_train[i] = z_np

np.save("encoded_train_3.npy", encoded_all_train)

encoded_all = np.load("encoded_test_3.npy")                # → (100, D, 11, 2)

print('encoded_all.shape 1 ',encoded_all.shape)

#encoded_all = np.load("predicted_encodings_p_12800.npy")

#encoded_all = encoded_all.swapaxes(1, 2)

#print('encoded_all.shape 2 ',encoded_all.shape)


enc_t = jnp.array(encoded_all)

for i in [9, 36, 83]: #range(outputs_test.shape[0]):

    if (i+1) % 1 == 0:

        data_i = outputs_test[i].reshape(-1, nx2*nx1)
        
        # 3) Load latent
        z_i = enc_t[i]
        #z_i = best_model.encoder_net(data_i)
        
        z_flat = z_i.transpose(1, 2, 0).reshape(n_time_steps*2, latent_dim)
        
        recon_flat = model.apply(best_params, z_flat, method=model.decode)

        reconstructed_i = recon_flat.reshape(n_time_steps*2, nx2*nx1)
        #reconstructed_i = best_model.decoder_net(z_i)
        
        print('data_i.shape', data_i.shape)
        mse_i = jnp.mean((reconstructed_i - data_i) ** 2)
        print('MSE = {:.5e}'.format(mse_i))
        reconstructed_i = reconstructed_i.reshape(1, nx2*nx1, n_time_steps, 2)

        for k in [40, 43]: 
            levels = np.linspace(0, 1, 6)

            fig, axs = plt.subplots(1, 3, figsize=(12, 3))

            # True
            phi_mag_true = jnp.sqrt(
                (outputs_test[i, :, k, 0].reshape((nx2, nx1)))**2 +
                (outputs_test[i, :, k, 1].reshape((nx2, nx1)))**2
            )
            
            cs1 = axs[0].contourf(
            jnp.array(x1_locations.reshape((nx2, nx1))),
            jnp.array(x2_locations.reshape((nx2, nx1))),
            jnp.array(phi_mag_true), cmap='seismic', levels=levels, vmin=0, vmax=1)


            axs[0].set_title(f'Ground Truth, Sample {i+1}, Timestep {k}')
            axs[0].set_xticks([-1.1, 0, 1.1])
            axs[0].set_yticks([-1.1, 0, 1.1])
            fig.colorbar(cs1, ax=axs[0])

            # Reconstructed
            phi_mag_recon = jnp.sqrt(
                (reconstructed_i[:, :, k, 0].reshape((nx2, nx1)))**2 +
                (reconstructed_i[:, :, k, 1].reshape((nx2, nx1)))**2
            )
            cs2 = axs[1].contourf(
                jnp.array(x1_locations.reshape((nx2, nx1))),
                jnp.array(x2_locations.reshape((nx2, nx1))),
                jnp.array(phi_mag_recon), cmap='seismic', levels=levels, vmin=0, vmax=1 )
            axs[1].set_title(f'Prediction, Sample {i+1}, Timestep {k}')
            axs[1].set_xticks([-1.1, 0, 1.1])
            axs[1].set_yticks([-1.1, 0, 1.1])
            fig.colorbar(cs2, ax=axs[1])

            # Absolute error magnitude
            abs_error = jnp.abs(phi_mag_true - phi_mag_recon).reshape((nx2, nx1))

            cs2 = axs[2].contourf(
                jnp.array(x1_locations.reshape((nx2, nx1))),
                jnp.array(x2_locations.reshape((nx2, nx1))),
                np.array(abs_error),
                cmap="Oranges")
            axs[2].set_title(f'Abs Error, Sample {i+1}, Timestep {k}')
            axs[2].set_xticks([-1.1, 0, 1.1])
            axs[2].set_yticks([-1.1, 0, 1.1])
            fig.colorbar(cs2, ax=axs[2])

            plt.tight_layout()

            if save:
                filename = os.path.join(resultdir_, f'Test-AE_{i+1}_time_{k}.pdf')
                fig.savefig(filename)
                plt.close(fig)
            else:
                plt.show()

best_latent_dim = latent_dim
print(f"BEST LATENT DIMENSION: {best_latent_dim}, TEST RECONSTRUCTION ERROR: {best_loss}")

with open(os.path.join(resultdir, f'best-pretrained-autoencoder-MLP_modelparams_latendim={best_latent_dim}.pkl'), 'wb') as f:
        pickle.dump(best_params, f)


if save == True and cluster == True:
    print ("------END------")
    sys.stdout = orig_stdout
    q.close()                
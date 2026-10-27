import jax
import jax.numpy as jnp
from jax import random
import flax.linen as nn
import seaborn as sns 
sns.set()

import warnings
warnings.filterwarnings("ignore")

key = random.PRNGKey(0)

class DenseNet(nn.Module):
    layersizes: list = None
    activation: callable = nn.sigmoid
    
    def setup(self):
        if self.layersizes is None:
            self.layersizes = [2, 32, 32, 32, 1]
            
        self.input_dim = self.layersizes[0]
        self.hidden_sizes = self.layersizes[1:-1]
        self.output_dim = self.layersizes[-1]
        
        self.nlayers = len(self.hidden_sizes) + 1
        
        self.layers = [nn.Dense(self.layersizes[i+1]) for i in range(self.nlayers)]


    def __call__(self, x):
        for i in range(self.nlayers-1):
            x = self.activation(self.layers[i](x))
         
        # no activation for last layer
        out = self.layers[-1](x)

        return out

    def model_capacity(self, params):
        """
        Prints the number of parameters in the network
        """
        number_of_learnable_params = sum(p.size for p in jax.tree_util.tree_leaves(params))
        print("\nThe number of learnable parameters in the model: %d" % number_of_learnable_params)



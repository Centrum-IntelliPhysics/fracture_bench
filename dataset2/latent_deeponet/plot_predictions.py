"""
plot_predictions.py — Latent-DeepONet Dataset 2
Visual formatting matches the benchmark plotter (vertical colorbars, same panel layout).
Saves per-sample .npy dicts compatible with plotting5.py.
"""
import os, pickle, time
import numpy as np
import jax, jax.numpy as jnp
import jax.nn as jnn
import flax.linen as nn
import optax
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from flax.training import train_state

# ── font ──────────────────────────────────────────────────────────────────────
_fp = 'times.ttf'
if os.path.exists(_fp):
    font_manager.fontManager.addfont(_fp)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
})

# ── paths ─────────────────────────────────────────────────────────────────────
_data_dir    = '../../data/dataset2'
_enc_dir     = '.'
_enc_params  = 'encoder/Latent-operator_results/seed=0/Autoencoder_MLP/best-pretrained-autoencoder-MLP_params_latent=1024.pkl'
_don_weights = './results_deeponet/deeponet_p_1024.npy'
_out_dir     = './fig_data_ldon'
_plot_dir    = './plots_deeponet'
os.makedirs(_out_dir,  exist_ok=True)
os.makedirs(_plot_dir, exist_ok=True)

H, W  = 128, 256
p     = 1024
b_c   = 2
EXTENT = (0.0, 4.0, 0.0, 8.0)   # (xmin, xmax, ymin, ymax) — matches plotting5.py

# samples matching other models: (sample_id_1based_within_case, case)
SAMPLES = [
    (46, 1), (80, 1),
    (12, 2), (49, 2),
    (20, 3), (57, 3),
    (18, 4), (55, 4),
]

# ── DenseNet — exact copy of networks.py ─────────────────────────────────────
class DenseNet(nn.Module):
    layersizes: list = None
    activation: callable = nn.sigmoid

    def setup(self):
        if self.layersizes is None:
            self.layersizes = [2, 32, 32, 32, 1]
        self.input_dim    = self.layersizes[0]
        self.hidden_sizes = self.layersizes[1:-1]
        self.output_dim   = self.layersizes[-1]
        self.nlayers      = len(self.hidden_sizes) + 1
        self.layers       = [nn.Dense(self.layersizes[i+1]) for i in range(self.nlayers)]

    def __call__(self, x):
        for i in range(self.nlayers - 1):
            x = self.activation(self.layers[i](x))
        return self.layers[-1](x)

class Autoencoder_MLP(nn.Module):
    encoder_net: nn.Module
    decoder_net: nn.Module

    @nn.compact
    def __call__(self, x):
        return self.decoder_net(self.encoder_net(x))

    def encode(self, x): return self.encoder_net(x)
    def decode(self, z): return self.decoder_net(z)

import jax.nn.initializers as init

class CNNBranchNet(nn.Module):
    final_dim: int

    @nn.compact
    def __call__(self, x, train: bool = True):
        b = x.shape[0]
        x = x.reshape(b, H, W, b_c)

        def res(block_in, out_ch, stride=(1,1)):
            y = nn.Conv(out_ch, (3,3), strides=stride, padding='SAME',
                        kernel_init=init.he_normal(), bias_init=init.zeros)(block_in)
            y = nn.swish(y)
            y = nn.Conv(out_ch, (3,3), strides=(1,1), padding='SAME',
                        kernel_init=init.he_normal(), bias_init=init.zeros)(y)
            sc = block_in
            if sc.shape != y.shape:
                sc = nn.Conv(out_ch, (1,1), strides=stride, padding='SAME',
                             kernel_init=init.he_normal(), bias_init=init.zeros)(sc)
            return nn.swish(y + sc)

        x = res(x,  32, (1,1))
        x = res(x,  64, (1,2))
        x = res(x, 128, (2,2))
        x = res(x, 256, (2,2))
        x = nn.avg_pool(x, window_shape=(8,8), strides=(8,8), padding='VALID')
        x = x.reshape(b, -1)
        x = nn.Dense(512)(x); x = nn.gelu(x)
        x = nn.Dropout(0.05, deterministic=not train)(x)
        x = nn.Dense(512)(x); x = nn.gelu(x)
        return nn.Dense(self.final_dim)(x)

class DeepONet(nn.Module):
    branch_net: nn.Module
    trunk_net:  nn.Module

    @nn.compact
    def __call__(self, branch_inputs, trunk_inputs, train: bool = True):
        return self.branch_net(branch_inputs.reshape(branch_inputs.shape[0], -1), train=train)

# ── data ──────────────────────────────────────────────────────────────────────
def _minmax_norm(x):
    return (x - x.min()) / (x.max() - x.min())

def load_all_test():
    te = [np.load(os.path.join(_data_dir, f'test_case{i}.npz')) for i in range(1,5)]
    phase = np.concatenate([d['phase_field'] for d in te], axis=0)  # (400,T,H,W,1)
    e_raw = np.concatenate([d['e_field']     for d in te], axis=0)  # (400,H,W,1)

    init_ph  = phase[:, 0,  :, :, 0]   # (400,H,W)
    final_ph = phase[:, -1, :, :, 0]   # (400,H,W)
    e0       = _minmax_norm(e_raw[:,:,:,0])  # (400,H,W) normalised

    P = H * W
    x = np.linspace(0., 4., H); y = np.linspace(0., 8., W)
    xx, yy = np.meshgrid(x, y, indexing='ij')
    trunk = np.stack([xx.ravel(), yy.ravel()], axis=-1)

    branch = np.concatenate([init_ph[:,:,:,None],
                              e0[:,:,:,None]], axis=-1).reshape(400, P, 2)
    return branch, trunk, final_ph, init_ph, e_raw[:,:,:,0]

# ── plotting helper (matches benchmark style) ─────────────────────────────────
def plot_sample(d, save_path, extent, vmax_err=0.5):
    # _T fields are already transposed (W,H); others need .T
    inp_e   = d.get("input_e",    None)
    inp_pf  = d.get("input_phase", None)
    true_T  = d.get("true_T")
    pred_T  = d.get("pred_T")
    err_T   = d.get("abs_error_T")
    sid     = int(d.get("sample_id_1based", -1))
    case    = int(d.get("case", -1))
    max_err = float(d.get("max_abs_error", np.nan))

    panels = [
        ("Input E",          inp_e.T,   None,          "cividis"),
        ("Input Phase",      inp_pf.T,  (0, 1),        "seismic"),
        ("True",             true_T,    (0, 1),        "seismic"),
        ("Latent-DeepONet",  pred_T,    (0, 1),        "seismic"),
        ("Abs Error",        err_T,     (0, vmax_err), "Oranges"),
    ]

    ncols = len(panels)
    fig, axes = plt.subplots(1, ncols, figsize=(4.5 * ncols, 4.2))
    plt.subplots_adjust(wspace=0.1, bottom=0.1)

    for ax, (ttl, img, vlim, cmap) in zip(axes, panels):
        kw = dict(extent=extent, origin="lower", cmap=cmap)
        if vlim is not None:
            kw.update(vmin=vlim[0], vmax=vlim[1])
        im = ax.imshow(img, **kw)
        ax.set_title(ttl, fontsize=18, fontweight="bold")
        ax.axis("off")
        fig.colorbar(im, ax=ax, orientation="vertical", fraction=0.1, pad=0.01)

    if not np.isnan(max_err):
        axes[-1].text(0.5, -0.08, f"max |error| = {max_err:.2e}",
                      transform=axes[-1].transAxes,
                      ha='center', va='top', fontsize=14)

    fig.suptitle(f"Latent-DeepONet — Dataset 2 | sample {sid}, case {case}",
                 fontsize=18, y=1.02)
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path + ".png", dpi=300, bbox_inches="tight")
    plt.savefig(save_path + ".pdf", bbox_inches="tight")
    plt.close()
    print(f"[saved] {save_path}.png / .pdf")

# ── build models ──────────────────────────────────────────────────────────────
print("Building models...")
key = jax.random.PRNGKey(0)

enc_net  = DenseNet(layersizes=[H*W, 1024, 256, 256, p], activation=jnn.leaky_relu)
dec_net  = DenseNet(layersizes=[p,   256,  256, 1024, H*W], activation=jnn.leaky_relu)
ae_model = Autoencoder_MLP(encoder_net=enc_net, decoder_net=dec_net)
with open(_enc_params, 'rb') as f:
    ae_params = pickle.load(f)
print("  Encoder params loaded.")

don_model = DeepONet(CNNBranchNet(final_dim=p),
                     DenseNet([2, 256, 512, 512, p]))
dummy_b   = jnp.ones((1, H*W, b_c))
dummy_t   = jnp.ones((1, 2))
don_vars  = don_model.init({'params': key, 'dropout': jax.random.PRNGKey(1)},
                            dummy_b, dummy_t, train=True)
don_state = train_state.TrainState.create(
    apply_fn=don_model.apply, params=don_vars['params'], tx=optax.adam(1e-3))
saved     = np.load(_don_weights, allow_pickle=True).item()
don_state = don_state.replace(params=saved['params'])
print("  DON weights loaded.")

# ── inference ─────────────────────────────────────────────────────────────────
print("Loading data & running inference...")
branch, trunk, final_ph, init_ph, e_raw = load_all_test()

t0 = time.time()
pred_latent = don_state.apply_fn(
    {'params': don_state.params}, branch, trunk,
    train=False, rngs={'dropout': jax.random.PRNGKey(0)})
t1 = time.time()
print(f"  Inference: {(t1-t0)*1000/400:.2f} ms/sample")

pred_phys = np.array(
    ae_model.apply(ae_params, jnp.array(pred_latent), method=ae_model.decode)
).reshape(400, H, W)
print("  Decoding done.")

# ── save & plot each sample ───────────────────────────────────────────────────
for sid_case, case in SAMPLES:
    g = (case - 1) * 100 + (sid_case - 1)   # global index into 400

    true_T = final_ph[g].T    # (W, H) — ready for imshow
    pred_T = pred_phys[g].T   # (W, H)
    err_T  = np.abs(true_T - pred_T)
    inp_e  = e_raw[g]         # (H, W) — plotter will call .T
    inp_ph = init_ph[g]       # (H, W)
    max_err = float(err_T.max())
    mse     = float(np.mean((pred_T - true_T)**2))

    # save benchmark-format dict
    fname = f'ldon_sample_{sid_case}_data_case{case}.npy'
    np.save(os.path.join(_out_dir, fname), {
        'input_e':          inp_e,
        'input_phase':      inp_ph,
        'true_T':           true_T,
        'pred_T':           pred_T,
        'abs_error_T':      err_T,
        'sample_id_1based': sid_case,
        'case':             case,
        'max_abs_error':    max_err,
        'mse':              mse,
    })

    # standalone plot
    d = {
        'input_e': inp_e, 'input_phase': inp_ph,
        'true_T': true_T, 'pred_T': pred_T, 'abs_error_T': err_T,
        'sample_id_1based': sid_case, 'case': case, 'max_abs_error': max_err,
    }
    save_base = os.path.join(_plot_dir, f'LDON_dataset2_sample{sid_case}_case{case}')
    plot_sample(d, save_base, extent=EXTENT, vmax_err=0.5)
    print(f"  sample {sid_case} case {case}  MSE={mse:.3e}")

print(f"\nPlots  → {_plot_dir}")
print(f"Data   → {_out_dir}")

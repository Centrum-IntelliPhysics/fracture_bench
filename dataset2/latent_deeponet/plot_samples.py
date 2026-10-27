"""
plot_samples.py — plot input / ground truth / latent MSE for random test samples.
Run on Rockfish: python3 plot_samples.py
"""
import os, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# ── font ──────────────────────────────────────────────────────────────────────
_fp = 'times.ttf'
if os.path.exists(_fp):
    font_manager.fontManager.addfont(_fp)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix", "font.size": 10,
})

# ── load raw test data ────────────────────────────────────────────────────────
_data_dir = '../../data/dataset2'
test_files = [os.path.join(_data_dir, f'test_case{i}.npz') for i in range(1, 5)]

phase_all, e_all, case_ids = [], [], []
for case_idx, f in enumerate(test_files):
    d = np.load(f)
    phase_all.append(d['phase_field'])   # (100, T, H, W, 1)
    e_all.append(d['e_field'])           # (100, H, W, 1)
    case_ids.extend([case_idx + 1] * 100)

phase_all = np.concatenate(phase_all, axis=0)   # (400, T, H, W, 1)
e_all     = np.concatenate(e_all,     axis=0)   # (400, H, W, 1)
case_ids  = np.array(case_ids)                  # (400,)

# ── load per-sample latent MSE ────────────────────────────────────────────────
sample_mse = np.load('./test_sample_mse.npy')   # (400,)

# ── pick samples ──────────────────────────────────────────────────────────────
np.random.seed(42)
sample_indices = np.random.choice(400, size=8, replace=False)
sample_indices = sorted(sample_indices)

# ── plot ──────────────────────────────────────────────────────────────────────
nrows = len(sample_indices)
fig, axes = plt.subplots(nrows, 3, figsize=(12, 3.2 * nrows))

cmap_phase = "seismic"
cmap_e     = "cividis"

for row, idx in enumerate(sample_indices):
    ax_e   = axes[row, 0]
    ax_in  = axes[row, 1]
    ax_gt  = axes[row, 2]

    e_field   = e_all[idx, :, :, 0]              # (H, W)
    init_ph   = phase_all[idx, 0,  :, :, 0]     # initial phase
    final_ph  = phase_all[idx, -1, :, :, 0]     # ground truth final phase

    extent = [0, 8, 0, 4]   # [x_min, x_max, y_min, y_max]

    im0 = ax_e.imshow(e_field.T,  origin='lower', extent=extent, cmap=cmap_e)
    im1 = ax_in.imshow(init_ph.T, origin='lower', extent=extent,
                       cmap=cmap_phase, vmin=0, vmax=1)
    im2 = ax_gt.imshow(final_ph.T, origin='lower', extent=extent,
                       cmap=cmap_phase, vmin=0, vmax=1)

    fig.colorbar(im0, ax=ax_e,  fraction=0.046, pad=0.04)
    fig.colorbar(im1, ax=ax_in, fraction=0.046, pad=0.04)
    fig.colorbar(im2, ax=ax_gt, fraction=0.046, pad=0.04)

    ax_e.set_ylabel(f"sample {idx}\n(case {case_ids[idx]})", fontsize=9)
    ax_gt.set_title(f"Latent MSE = {sample_mse[idx]:.2e}", fontsize=9, color='red')

    for ax in [ax_e, ax_in, ax_gt]:
        ax.set_xticks([]); ax.set_yticks([])

axes[0, 0].set_title("E field (input)",        fontsize=11)
axes[0, 1].set_title("Initial phase (input)",  fontsize=11)
axes[0, 2].set_title("Final phase (truth)",    fontsize=11)

plt.suptitle("Latent-DeepONet — Dataset 2: input vs ground truth\n"
             "(latent-space MSE shown per sample)", fontsize=12, y=1.005)
plt.tight_layout()

os.makedirs('plots_deeponet', exist_ok=True)
plt.savefig('plots_deeponet/sample_results.pdf', bbox_inches='tight', dpi=200)
plt.savefig('plots_deeponet/sample_results.png', bbox_inches='tight', dpi=200)
print("Saved → plots_deeponet/sample_results.pdf / .png")

# ── print summary table ───────────────────────────────────────────────────────
print(f"\n{'Sample':>8} {'Case':>6} {'Latent MSE':>12}")
for idx in sample_indices:
    print(f"{idx:>8} {case_ids[idx]:>6} {sample_mse[idx]:>12.4e}")
print(f"\nOverall mean MSE = {sample_mse.mean():.4e}")

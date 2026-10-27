# Fracture-Bench

Training code for the surrogate models in *Fracture-Bench: A Controlled Benchmark Suite for Machine Learning Surrogates in Phase-Field Fracture Mechanics*.

This repository contains code only. Trained weights, predictions and the datasets are not included.

## Datasets

| | Dataset 1 | Dataset 2 |
|---|---|---|
| Problem | Brittle fracture (`AT2`, vector phase field) in a perforated hyperelastic plate under GRF boundary loading | Cohesive fracture (`PF-CZM`) in a heterogeneous plate with two circular inclusions |
| Size | 1,000 simulations, 900 train / 100 test | 4,000 simulations (4 inclusion configurations × 1,000), 3,600 train / 400 test |
| Grid, load steps | 128 × 128, 44 | 128 × 256, 31 |
| Archive | https://doi.org/10.7281/T1XFF19O | https://doi.org/10.7281/T1RZFI3I |
| Simulation and preprocessing code | [GitHub](https://github.com/Centrum-IntelliPhysics/Benchmark-Data--Phase-field-fracture-in-hyperelastic-material) | [GitHub](https://github.com/Centrum-IntelliPhysics/Benchmark_Data_Phase_field_fracture_in_fgm) |

Download `train.npz` and `test.npz` from the Dataset 1 archive, and `train_test_data.zip` from the Dataset 2 archive. Then:

```bash
mkdir -p data/dataset1 data/dataset2
mv train.npz test.npz data/dataset1/
python data/prepare_dataset1.py       # joins them into the single file the scripts read (~23 GB)
unzip -j train_test_data.zip -d data/dataset2/   # -j: files go directly into data/dataset2/
```

which gives

```
data/
  dataset1/processed_1000simulation_data_structured_128pixels.npz
  dataset2/train_case{1,2,3,4}.npz
  dataset2/test_case{1,2,3,4}.npz
```

After the join, `train.npz` and `test.npz` can be deleted. See `data/README.md` for details.

## Layout

```
dataset1/                              input u(x,0)  ->  vector phase field d(x,t)
  fno/{11,22,44}_load_steps/           3D FNO over (t, x, y)
  deeponet/{11,22,44}_load_steps/      DeepONet, CNN branch, trunk on (t, x, y)
  latent_deeponet/{11,22,44}_load_steps/
    encoder/                           MLP autoencoder (latent dimension 256); run first
    train.py                           DeepONet in the latent space
  unet/  cddpm/                        to be added

dataset2/                              input [d(x,0), E(x)]  ->  phase field d(x,t_f)
  fno/                                 2D FNO
  deeponet/                            DeepONet, CNN-ResNet branch, trunk on (x, y)
  latent_deeponet/
    encoder/                           MLP autoencoder (latent dimension 1024); run first
    train.py                           DeepONet in the latent space
    test_only.py                       reloads the trained weights, writes per-sample test MSE
    plot_predictions.py, plot_samples.py
  unet/  cddpm/                        to be added
```

The 11-, 22- and 44-step folders of Dataset 1 train on every 4th, every 2nd and every stored load step, respectively.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The models were trained on single NVIDIA A100 GPUs. For GPU training, install the CUDA build of JAX that matches your system (see the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html)).

## Running

Run every script from its own folder; all paths are relative to it.

FNO and DeepONet, for example Dataset 1 with 11 load steps:

```bash
cd dataset1/fno/11_load_steps
python train.py
```

Latent DeepONet is trained in two stages. Train the autoencoder first; it writes the encoded training and test sets that the operator reads.

```bash
cd dataset1/latent_deeponet/11_load_steps/encoder
python encoder.py           # writes encoded_train_3.npy, encoded_test_3.npy
cd ..
python train.py
```

```bash
cd dataset2/latent_deeponet/encoder
python encoder.py           # writes Latent-operator_results/seed=0/Autoencoder_MLP/
cd ..
python train.py             # writes results_deeponet/deeponet_p_1024.npy
python test_only.py         # per-sample test MSE
python plot_predictions.py  # decoded predictions vs. ground truth
```

Each `train.py` trains, evaluates on the test set and plots in one run. Checkpoints go to `results_width/` (FNO) or `results_deeponet/` (DeepONet and Latent DeepONet) inside the run folder.

## Notes

- The training losses differ between architectures and are listed in the paper. All models are compared with the same test metric: the masked MSE for Dataset 1 and the MSE for Dataset 2.
- Normalization is fixed inside the scripts. Dataset 1 displacements are scaled by 10⁴, masked inside the hole, and min-max normalized with training-set constants. For Dataset 2, E(x) is min-max normalized.
- Dataset 1 DeepONet did not reach the error threshold at 44 load steps; that configuration is included for completeness.
- Figures use Times New Roman when a `times.ttf` file is in the run folder; otherwise the matplotlib default font is used.

## Citation

If you use this code or the datasets, please cite the paper (reference to be added on publication) and the two dataset DOIs above.

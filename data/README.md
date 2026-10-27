# Data

The datasets are not stored in this repository. The training scripts expect:

```
data/
  dataset1/processed_1000simulation_data_structured_128pixels.npz
  dataset2/train_case1.npz ... train_case4.npz
  dataset2/test_case1.npz  ... test_case4.npz
```

## Dataset 1

https://doi.org/10.7281/T1XFF19O

1. Download `train.npz` (900 samples, 19.3 GB) and `test.npz` (100 samples, 2.1 GB) into `data/dataset1/`.
2. From the repository root, run `python data/prepare_dataset1.py`.

The script joins the two files, train first and test second, into `processed_1000simulation_data_structured_128pixels.npz`. It copies the arrays in chunks, so memory use stays low, but it needs about 23 GB of free disk space. The training scripts then use samples 0–899 for training and 900–999 for testing, which is the archive's split. Afterwards, `train.npz` and `test.npz` can be deleted.

## Dataset 2

https://doi.org/10.7281/T1RZFI3I

Download `train_test_data.zip` (39.7 GB) and unzip it with `unzip -j train_test_data.zip -d data/dataset2/`. The `-j` flag puts the files directly in `data/dataset2/`, whatever folder they are stored under inside the zip. It contains `train_case{1-4}.npz` (900 samples per inclusion configuration) and `test_case{1-4}.npz` (100 per configuration). No further processing is needed.

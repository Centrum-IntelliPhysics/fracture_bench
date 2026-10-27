"""Join the Dataset 1 archive files into the single file the training scripts read.

The archive (https://doi.org/10.7281/T1XFF19O) ships the split as train.npz
(900 samples) and test.npz (100 samples). The Dataset 1 scripts read one file
and take samples 0-899 for training and 900-999 for testing, so this script
writes train followed by test into

    data/dataset1/processed_1000simulation_data_structured_128pixels.npz

Arrays are copied in chunks, so memory use stays small; the output needs about
23 GB of free disk space.

Usage (from the repository root):
    python data/prepare_dataset1.py
    python data/prepare_dataset1.py --train path/to/train.npz --test path/to/test.npz
"""
import argparse
import os
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE_KEYS = ("displacement_field", "phase_field")    # stacked along the sample axis
SHARED_KEYS = ("grid_x", "grid_y", "time_steps")       # identical in both files
CHUNK = 64 * 2**20


def open_member(zf, key):
    """Open '<key>.npy' inside an npz and return (file object, shape, dtype)."""
    f = zf.open(key + ".npy")
    version = np.lib.format.read_magic(f)
    if version == (1, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
    else:
        shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
    if fortran:
        raise ValueError(f"{key}: Fortran-ordered arrays are not supported")
    return f, shape, dtype


def copy_bytes(src, dst):
    while True:
        block = src.read(CHUNK)
        if not block:
            break
        dst.write(block)


def write_member(zout, key, shape, dtype, sources):
    with zout.open(key + ".npy", mode="w", force_zip64=True) as dst:
        header = {"descr": np.lib.format.dtype_to_descr(dtype),
                  "fortran_order": False, "shape": tuple(shape)}
        np.lib.format.write_array_header_2_0(dst, header)
        for src in sources:
            copy_bytes(src, dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default=os.path.join(HERE, "dataset1", "train.npz"))
    ap.add_argument("--test", default=os.path.join(HERE, "dataset1", "test.npz"))
    ap.add_argument("--out", default=os.path.join(
        HERE, "dataset1", "processed_1000simulation_data_structured_128pixels.npz"))
    args = ap.parse_args()

    with zipfile.ZipFile(args.train) as ztr, zipfile.ZipFile(args.test) as zte:
        keys_tr = {n[:-4] for n in ztr.namelist() if n.endswith(".npy")}
        keys_te = {n[:-4] for n in zte.namelist() if n.endswith(".npy")}
        missing = [k for k in SAMPLE_KEYS + SHARED_KEYS if k not in keys_tr or k not in keys_te]
        if missing:
            raise SystemExit(f"missing arrays {missing}; train.npz has {sorted(keys_tr)}, "
                             f"test.npz has {sorted(keys_te)}")

        with zipfile.ZipFile(args.out, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zout:
            for key in SAMPLE_KEYS:
                ftr, shape_tr, dtype_tr = open_member(ztr, key)
                fte, shape_te, dtype_te = open_member(zte, key)
                if dtype_tr != dtype_te or shape_tr[1:] != shape_te[1:]:
                    raise SystemExit(f"{key}: train {shape_tr} {dtype_tr} and test {shape_te} {dtype_te} "
                                     "cannot be stacked")
                shape = (shape_tr[0] + shape_te[0],) + tuple(shape_tr[1:])
                print(f"{key}: {shape_tr[0]} train + {shape_te[0]} test -> {shape}")
                write_member(zout, key, shape, dtype_tr, (ftr, fte))
            for key in SHARED_KEYS:
                a, b = np.load(args.train)[key], np.load(args.test)[key]
                if not np.array_equal(a, b):
                    raise SystemExit(f"{key} differs between train.npz and test.npz")
                f, shape, dtype = open_member(ztr, key)
                write_member(zout, key, shape, dtype, (f,))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

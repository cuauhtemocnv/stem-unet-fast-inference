"""Calibration / evaluation data: the HDF5 training sets of the 1e6 e-/A^2 models (already Poisson-noised at creation).
Models and data are the *_cal* versions: abTEM 1.0.9 PRISM intensity bug corrected (each image divided by c(d_f)
before blur and Poisson noise, so the dose is correct).

images [N, 19, 201, 201] float32 (counts), masks [N, 19, 201, 201] uint8 (filled disks R = 1 A, N_min = 16).
Split = the member's own train/test split (sklearn train_test_split, test 20 %, random_state = member seed), as in
training.  Calibration AND evaluation both come from the held-out test split (never seen in training), cut into two
disjoint parts: n_calib windows for INT8 calibration, the rest for evaluation.
Caveat: the windows are sliding 19-frame windows over the same simulated series (noise and blur redrawn per window), so
test windows can share underlying simulations with training windows; a fully independent check uses the held-out
cascade volumes of the paper evaluation (see ROADMAP.md).
"""
import os
import numpy as np
import h5py
import torch
from sklearn.model_selection import train_test_split

BLURS = {"00_01": (0.01, 0.10), "01_02": (0.10, 0.20), "02_03": (0.20, 0.30), "03_04": (0.30, 0.40), "04_05": (0.40, 0.50)}


def _root(var: str) -> str:
    """Data / checkpoint locations come from the environment (see README: STEMQ_DATA, STEMQ_CKPT)."""
    p = os.environ.get(var)
    if not p:
        raise RuntimeError(f"set {var} (see README, 'Data and checkpoints')")
    return p


def h5_path(blur: str) -> str:
    return f"{_root('STEMQ_DATA')}/combined_masks_{blur}_diskR1_cal.h5"


def ckpt_path(blur: str, member: int, version: str = "v2") -> str:
    return f"{_root('STEMQ_CKPT')}/checkpoints_60nm_sigmoid_al_deeper_{blur}_combinedalinad_diskR1_cal/ensemble_sigmoid_{version}/member_{member:02d}.pt"


def member_seed(ckpt: str) -> int:
    return int(torch.load(ckpt, map_location="cpu", weights_only=False)["seed"])


def split(n: int, seed: int):
    return train_test_split(np.arange(n), test_size=0.2, shuffle=True, random_state=seed)


def minmax(x: np.ndarray) -> np.ndarray:
    """Per-channel min-max to [0, 1] (as in training). x: [C, H, W] or [B, C, H, W]."""
    mn = x.min(axis=(-2, -1), keepdims=True); mx = x.max(axis=(-2, -1), keepdims=True)
    return (x - mn) / np.where(mx > mn, mx - mn, 1.0)


def load_samples(blur: str, idx, with_masks: bool = True):
    """Return (X [n,19,201,201] float32 normalised, Y uint8 or None) for the given dataset indices."""
    idx = np.sort(np.asarray(idx))
    with h5py.File(h5_path(blur), "r") as f:
        X = np.stack([minmax(f["images"][i].astype(np.float32)) for i in idx]).astype(np.float32)
        Y = np.stack([f["masks"][i] for i in idx]).astype(np.uint8) if with_masks else None
    return X, Y


def calib_and_test(blur: str, seed: int, n_calib: int = 64, n_test: int = 0, rng_seed: int = 0):
    """Disjoint (calibration, evaluation) indices, both from the member's held-out test split.  n_test = 0: all the rest."""
    with h5py.File(h5_path(blur), "r") as f:
        n = f["images"].shape[0]
    _, te = split(n, seed)
    te = np.random.default_rng(rng_seed).permutation(te)
    ci = te[:n_calib]; rest = te[n_calib:]
    ti = rest if n_test <= 0 else rest[:n_test]
    assert not set(ci) & set(ti)
    return np.sort(ci), np.sort(ti)

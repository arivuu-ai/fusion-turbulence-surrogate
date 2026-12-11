"""Loading, preprocessing and splitting of the Landreman et al. (2025) GX flux-tube dataset."""
from pathlib import Path

import h5py
import numpy as np

H5 = Path(__file__).resolve().parents[1] / "data/raw/20250102-01_GX_stellarator_dataset.h5"

# Channel order: bmag, gbdrift, cvdrift, gbdrift0/shat, gds2, gds21/shat, gds22/shat^2
POSITIVE = [0, 4, 6]  # strictly positive, heavy tailed -> log
ODD = [3, 5]  # change sign under the z -> -z parity transform
UNSTABLE_Q = 0.1  # threshold used in the paper's demo script
QUASR_CLASSES = (3, 4)


def load(path=H5):
    with h5py.File(path, "r") as f:
        g = f["varied_gradient_simulations"]
        d = dict(
            x=f["raw_feature_tensor"][()].astype(np.float32),  # (N, 96, 7)
            grads=np.stack([g["a_over_LT"][()], g["a_over_Ln"][()]], 1).astype(np.float32),
            Q=g["Q_avgs"][()].astype(np.float32),
            Qz=g["Q_avgs_vs_z"][()].astype(np.float32),
            eq_class=f["equilibrium_class"][()],
            eq_file=f["equilibrium_files"][()],
        )
    d["x"] = d["x"].transpose(0, 2, 1).copy()  # (N, 7, 96)
    return d


def transform(x):
    """log for positive channels, asinh (odd, so parity-compatible) for signed ones."""
    out = np.arcsinh(x)
    out[:, POSITIVE] = np.log(x[:, POSITIVE])
    return out


def fit_scaler(xt):
    mean = xt.mean((0, 2), keepdims=True)
    mean[:, ODD] = 0.0  # keep odd channels odd
    std = np.sqrt(((xt - mean) ** 2).mean((0, 2), keepdims=True))
    return mean, std


def splits(d, mode, seed=0):
    """Splits grouped by equilibrium, so flux tubes of one device never straddle train/test.

    mode='id'  : 80/10/10 over all equilibria.
    mode='ood' : train/val on synthetic equilibria (classes 0-2), test on all QUASR tubes.
    """
    rng = np.random.default_rng(seed)
    _, gid = np.unique(d["eq_file"], return_inverse=True)
    quasr = np.isin(d["eq_class"], QUASR_CLASSES)
    pool = np.ones_like(quasr) if mode == "id" else ~quasr
    groups = rng.permutation(np.unique(gid[pool]))
    n = len(groups)
    if mode == "id":
        cut = [int(0.8 * n), int(0.9 * n)]
    else:
        cut = [int(0.9 * n), n]
    tr, va, te = np.split(groups, cut)
    idx = lambda gs: np.flatnonzero(pool & np.isin(gid, gs))
    test = idx(te) if mode == "id" else np.flatnonzero(quasr)
    return idx(tr), idx(va), test

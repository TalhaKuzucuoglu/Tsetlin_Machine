#!/usr/bin/env python3
"""
UCI-HAR raw inertial signals + Booleanization, as in Section 2.4 of
"Sensor-Modality-Aware HAR with the Convolutional Tsetlin Machine" (Sensors 2026).

"""

import os
import numpy as np

CHANNELS = ["body_acc_x", "body_acc_y", "body_acc_z",
            "body_gyro_x", "body_gyro_y", "body_gyro_z",
            "total_acc_x", "total_acc_y", "total_acc_z"]
CLASSES = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS",
           "SITTING", "STANDING", "LAYING"]
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROOT = os.path.join(HERE, "data", "UCI HAR Dataset")


def load_split(split, root=DEFAULT_ROOT):
    """Returns X (N, 9, 128) float32, y (N,) in 0..5, subject (N,)."""
    cache = os.path.join(root, f"raw_{split}.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return d["X"], d["y"], d["subject"]
    sig = os.path.join(root, split, "Inertial Signals")
    X = np.stack([np.loadtxt(os.path.join(sig, f"{c}_{split}.txt"), dtype=np.float32)
                  for c in CHANNELS], axis=1)
    y = np.loadtxt(os.path.join(root, split, f"y_{split}.txt"), dtype=np.int64) - 1
    subject = np.loadtxt(os.path.join(root, split, f"subject_{split}.txt"), dtype=np.int64)
    np.savez(cache, X=X, y=y, subject=subject)
    return X, y, subject


def load_uci_har(root=DEFAULT_ROOT):
    return load_split("train", root), load_split("test", root)


def subject_split(subject, val_frac=0.2, seed=0):
    """Subject-disjoint train/validation masks (the paper's 80/20 split)."""
    subs = np.unique(subject)
    rng = np.random.default_rng(seed)
    n_val = max(1, int(round(val_frac * len(subs))))
    val_subs = rng.choice(subs, n_val, replace=False)
    val = np.isin(subject, val_subs)
    return ~val, val


def _kmeans_1d(x, k, iters=50, seed=0):
    rng = np.random.default_rng(seed)
    if len(x) > 200_000:
        x = rng.choice(x, 200_000, replace=False)
    c = np.quantile(x, (np.arange(k) + 0.5) / k)
    for _ in range(iters):
        lab = np.abs(x[:, None] - c[None, :]).argmin(1)
        new = np.array([x[lab == j].mean() if np.any(lab == j) else c[j] for j in range(k)])
        if np.allclose(new, c):
            break
        c = new
    c = np.sort(c)
    return (c[1:] + c[:-1]) / 2


class Booleanizer:
    """n_bins bins per channel -> n_bins-1 thresholds.

    method: 'auto' (mean for 2 bins, quantile otherwise), 'mean', 'median',
            'quantile' (Q(b/n_bins): 20/40/60/80 % for 5 bins),
            'quantile_paper' (the paper's Q(b/B), B = number of thresholds:
            25/50/75/100 % for 5 bins; the last threshold is the training max),
            'uniform' (equal width), 'kmeans'
    encoding: 'thermometer' -> n_bins-1 bits  [x > theta_b]
              'onehot'      -> n_bins bits    [bin(x) == b]
    """

    def __init__(self, n_bins=5, method="auto", encoding="thermometer"):
        assert n_bins >= 2
        if method == "auto":
            method = "mean" if n_bins == 2 else "quantile"
        if method in ("mean", "median"):
            assert n_bins == 2, f"'{method}' gives a single threshold (n_bins=2)"
        self.n_bins, self.method, self.encoding = n_bins, method, encoding

    def fit(self, X):                                   
        flat = X.transpose(1, 0, 2).reshape(X.shape[1], -1)
        k = self.n_bins
        if self.method == "mean":
            th = flat.mean(1, keepdims=True)
        elif self.method == "median":
            th = np.median(flat, 1, keepdims=True)
        elif self.method == "quantile":
            th = np.quantile(flat, np.arange(1, k) / k, axis=1).T
        elif self.method == "quantile_paper":
            th = np.quantile(flat, np.arange(1, k) / (k - 1), axis=1).T
        elif self.method == "uniform":
            lo, hi = flat.min(1, keepdims=True), flat.max(1, keepdims=True)
            th = lo + (hi - lo) * np.arange(1, k)[None, :] / k
        elif self.method == "kmeans":
            th = np.stack([_kmeans_1d(f, k) for f in flat])
        else:
            raise ValueError(self.method)
        self.theta = th.astype(np.float32)             
        return self

    @property
    def bits_per_value(self):
        return self.n_bins - 1 if self.encoding == "thermometer" else self.n_bins

    def transform(self, X):
        """(N, C, W) floats -> (N, W, C, bits) uint8, time-major for the CTM."""
        Xt = X.transpose(0, 2, 1)[..., None]                     
        therm = Xt > self.theta[None, None, :, :]                  
        if self.encoding == "thermometer":
            return therm.astype(np.uint8)
        level = therm.sum(-1)                                      
        return (level[..., None] == np.arange(self.n_bins)).astype(np.uint8)

#!/usr/bin/env python3
"""
Convolutional Tsetlin Machine for multichannel time series (NumPy, from scratch).

A small-scale reproduction of the ideas in "Sensor-Modality-Aware Human Activity
Recognition with the Convolutional Tsetlin Machine" (Sensors 2026) on SYNTHETIC
signals, so it runs in about a minute on a laptop.

Pipeline
  raw signal (C channels x W steps)
    -> quantile thresholds per channel (fit on training data only)
    -> thermometer encoding: bit b of (channel c, time t) = [x > theta_{c,b}]
    -> sliding patch of length P that spans ALL channels, moves along time only
    -> literals = patch bits + their negations
    -> one bank of K clauses per class (first half +, second half -)
    -> class sum per class, prediction = argmax

Training (per example): update the true class with target 1 and one random other
class with target 0, using Type Ia / Ib / II feedback exactly as in ctm.py.

Run:
    python ctm_timeseries.py                # all experiments
    python ctm_timeseries.py --quick        # smaller and faster
    python ctm_timeseries.py --plot out.png # also save class templates
"""

import argparse
import time
import numpy as np

CHANNELS = ["acc_x", "acc_y", "acc_z", "gyro"]
CLASSES = ["walk", "run", "sit", "stand", "lie"]



# Synthetic "HAR-like" data

def make_signals(n_per_class, rng, W=64, noise=0.25):
    """Returns X of shape (N, 4, W) and labels y.

    walk / run : oscillation with a RANDOM PHASE (slow vs fast, small vs large)
    sit / stand: static, gravity vectors very close (the hard pair). The only
                 other cue is the gyroscope: standing has slight body sway,
                 sitting does not -- so the gyro carries UNIQUE information.
    lie        : static; gravity along x (easy)
    """
    t = np.arange(W)
    X, y = [], []
    for label, name in enumerate(CLASSES):
        for _ in range(n_per_class):
            s = np.zeros((4, W))
            if name in ("walk", "run"):
                cycles, amp = (4, rng.uniform(0.8, 1.1)) if name == "walk" else \
                              (8, rng.uniform(1.1, 1.5))
                cycles *= rng.uniform(0.9, 1.1)
                ph = rng.uniform(0, 2 * np.pi)               
                g = np.array([0.0, 1.0, 0.1])
                s[0] = amp * np.sin(2 * np.pi * cycles * t / W + ph)
                s[3] = 0.5 * amp * np.sin(2 * np.pi * cycles * t / W + ph + 1.2)
            else:
                g = {"sit": np.array([0.0, 0.90, 0.30]),
                     "stand": np.array([0.0, 1.00, 0.10]),
                     "lie": np.array([1.00, 0.0, 0.10])}[name]
                if name == "stand":                           
                    ph = rng.uniform(0, 2 * np.pi)
                    s[3] = 0.35 * np.sin(2 * np.pi * 1.5 * t / W + ph)
            g = g + rng.normal(0, 0.06, 3)                    
            s[:3] += g[:, None]
            s += rng.normal(0, noise, s.shape)                
            X.append(s)
            y.append(label)
    X, y = np.array(X), np.array(y)
    p = rng.permutation(len(y))
    return X[p], y[p]

class ThermometerEncoder:
    """n_bins bins -> n_bins-1 thresholds at quantiles b/n_bins, per channel."""

    def __init__(self, n_bins):
        self.n_bins = n_bins

    def fit(self, X):                                  
        qs = np.arange(1, self.n_bins) / self.n_bins
        flat = X.transpose(1, 0, 2).reshape(X.shape[1], -1)  
        self.theta = np.quantile(flat, qs, axis=1).T         
        return self

    def transform(self, X):                            
        return (X[..., None] > self.theta[None, :, None, :]).astype(np.uint8)


class TimeSeriesCTM:
    def __init__(self, n_classes, n_clauses=20, T=10, s=3.75, patch_len=24,
                 n_bins=4, n_states=100, use_position=False, seed=0):
        assert n_clauses % 2 == 0
        self.M, self.K, self.T, self.s = n_classes, n_clauses, T, s
        self.patch_len, self.n_bins = patch_len, n_bins
        self.N = n_states                   
        self.use_position = use_position     
        self.rng = np.random.default_rng(seed)
        self.polarity = np.array([1] * (n_clauses // 2) + [-1] * (n_clauses // 2))
        self.states = None

    def _literals(self, bits):
        """(N,C,W,B) bits -> (N, positions, 2F) literals (features + negations)."""
        N, C, W, B = bits.shape
        P = self.patch_len
        npos = W - P + 1
        out = np.empty((N, npos, 2 * self.F), dtype=np.uint8)
        for p in range(npos):
            feats = bits[:, :, p:p + P, :].reshape(N, -1)     
            if self.use_position:
                pos = (p > np.arange(npos - 1)).astype(np.uint8)
                feats = np.concatenate([feats, np.tile(pos, (N, 1))], axis=1)
            out[:, p, :self.F] = feats
            out[:, p, self.F:] = 1 - feats
        return out

    def _update(self, L, L0, c, target):
        K, T, s, rng = self.K, self.T, self.s, self.rng
        st = self.states[c]                                  
        include = st > self.N
        violated = L0 @ include.T.astype(np.float32)
        match = violated == 0
        out = match.any(axis=0)                               
        v = max(-T, min(T, int((out * self.polarity).sum())))

        p = (T - v) / (2 * T) if target == 1 else (T + v) / (2 * T)
        active = rng.random(K) < p
        pos, neg = self.polarity == 1, self.polarity == -1
        if target == 1:
            type1, type2 = active & pos, active & neg
        else:
            type1, type2 = active & neg, active & pos

        r_patch = rng.random(match.shape)
        r_patch[~match] = -1.0
        chosen = r_patch.argmax(axis=0)                       
        lit = L[chosen]                                        

        r = rng.random(st.shape)
        fired = out[:, None]
        ia = type1[:, None] & fired
        ib = type1[:, None] & ~fired
        ii = type2[:, None] & fired
        up = (ia & (lit == 1) & (r < (s - 1) / s)) | (ii & (lit == 0) & ~include)
        down = (ia & (lit == 0) & (r < 1 / s)) | (ib & (r < 1 / s))
        st += up.astype(np.int16)
        st -= down.astype(np.int16)
        np.clip(st, 1, 2 * self.N, out=st)

    def fit(self, X, y, epochs=30, X_val=None, y_val=None, verbose=True):
        self.enc = ThermometerEncoder(self.n_bins).fit(X)
        bits = self.enc.transform(X)
        n, C, W, B = bits.shape
        self.C, self.W, self.B = C, W, B
        npos = W - self.patch_len + 1
        self.F = C * self.patch_len * B + (npos - 1 if self.use_position else 0)
        L = self._literals(bits)
        if self.states is None:
            self.states = self.rng.choice(
                [self.N, self.N + 1], size=(self.M, self.K, 2 * self.F)).astype(np.int16)
        for epoch in range(1, epochs + 1):
            for i in self.rng.permutation(n):
                L0 = (1 - L[i]).astype(np.float32)
                self._update(L[i], L0, y[i], 1)                
                other = self.rng.integers(self.M - 1)
                other += other >= y[i]                        
                self._update(L[i], L0, other, 0)
            if verbose and X_val is not None and (epoch % 5 == 0 or epoch == epochs):
                tr = (self.predict(X) == y).mean() * 100
                te = (self.predict(X_val) == y_val).mean() * 100
                print(f"    epoch {epoch:3d}   train {tr:6.2f}%   test {te:6.2f}%")
        return self

    def class_sums(self, X):
        L = self._literals(self.enc.transform(X))
        include = (self.states > self.N).reshape(self.M * self.K, -1)
        nonempty = include.any(axis=1)                   
        inc = include.T.astype(np.float32)
        sums = np.zeros((len(X), self.M))
        for i0 in range(0, len(X), 32):
            Lb = L[i0:i0 + 32]
            violated = (1 - Lb).astype(np.float32) @ inc       
            out = (violated == 0).any(axis=1) & nonempty        
            out = out.reshape(len(Lb), self.M, self.K)
            sums[i0:i0 + 32] = (out * self.polarity).sum(axis=2)
        return sums

    def predict(self, X):
        return self.class_sums(X).argmax(axis=1)

    def class_templates(self):
        """Per class, how many POSITIVE clauses include each literal (summed over
        thresholds). Returns (pos, neg), each of shape (M, C, P)."""
        n = self.C * self.patch_len * self.B
        inc = self.states > self.N
        posc = self.polarity == 1
        shape = (self.M, self.C, self.patch_len, self.B)
        pos = inc[:, posc, :n].sum(1).reshape(shape).sum(-1)
        neg = inc[:, posc, self.F:self.F + n].sum(1).reshape(shape).sum(-1)
        return pos, neg

    def describe_clause(self, c, j, names, max_terms=10):
        """Readable form of clause j of class c."""
        inc = np.flatnonzero(self.states[c, j] > self.N)
        n = self.C * self.patch_len * self.B
        terms = []
        for k in inc:
            neg = k >= self.F
            f = k - self.F if neg else k
            if f >= n:
                terms.append(("NOT " if neg else "") + f"pos>{f - n}")
                continue
            ch, rest = divmod(f, self.patch_len * self.B)
            t, b = divmod(rest, self.B)
            th = self.enc.theta[ch, b]
            op = "<=" if neg else ">"
            terms.append(f"{names[ch]}[t+{t}] {op} {th:+.2f}")
        shown = " AND ".join(terms[:max_terms])
        more = f"  ... (+{len(terms) - max_terms} more)" if len(terms) > max_terms else ""
        return (shown if terms else "(empty clause)") + more


def accuracy(model, X, y):
    return (model.predict(X) == y).mean() * 100


def confusion(model, X, y, names):
    pred = model.predict(X)
    cm = np.zeros((len(names), len(names)), dtype=int)
    for a, b in zip(y, pred):
        cm[a, b] += 1
    w = max(len(n) for n in names) + 1
    print(" " * w + "".join(f"{n:>7s}" for n in names) + "   (rows = true class)")
    for i, n in enumerate(names):
        print(f"{n:<{w}s}" + "".join(f"{v:7d}" for v in cm[i]))


def train_eval(args, Xtr, ytr, Xte, yte, patch_len, n_bins, channels, seed):
    m = TimeSeriesCTM(len(CLASSES), args.clauses, args.T, args.s, patch_len,
                      n_bins, seed=seed, use_position=args.position)
    m.fit(Xtr[:, channels], ytr, epochs=args.epochs, verbose=False)
    return m, accuracy(m, Xte[:, channels], yte)


def plot_templates(model, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pos, neg = model.class_templates()
    fig, axes = plt.subplots(len(CLASSES), 2, figsize=(9, 1.6 * len(CLASSES)))
    top = max(pos.max(), neg.max(), 1)
    for m, name in enumerate(CLASSES):
        for k, (arr, cmap, lab) in enumerate([(pos, "Blues", "x > threshold"),
                                              (neg, "Reds", "NOT (x > threshold)")]):
            ax = axes[m, k]
            ax.imshow(arr[m], aspect="auto", cmap=cmap, vmin=0, vmax=top)
            ax.set_yticks(range(len(CHANNELS)))
            ax.set_yticklabels(CHANNELS, fontsize=6)
            ax.set_title(f"{name}: {lab}", fontsize=7)
            ax.tick_params(axis="x", labelsize=6)
    axes[-1, 0].set_xlabel("time inside patch")
    axes[-1, 1].set_xlabel("time inside patch")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"saved class templates to {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--clauses", type=int, default=20, help="clauses PER CLASS")
    ap.add_argument("--T", type=int, default=8)
    ap.add_argument("--s", type=float, default=3.75)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--patch", type=int, default=24, help="patch length for best model")
    ap.add_argument("--bins", type=int, default=4, help="bins for best model")
    ap.add_argument("--n-train", type=int, default=80, help="per class")
    ap.add_argument("--n-test", type=int, default=100, help="per class")
    ap.add_argument("--position", action="store_true",
                    help="add patch-position bits (breaks shift invariance)")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--plot", type=str, default=None)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    if args.quick:
        args.epochs, args.seeds, args.n_train = 12, 1, 50

    rng = np.random.default_rng(args.seed)
    Xtr, ytr = make_signals(args.n_train, rng, args.window)
    Xte, yte = make_signals(args.n_test, rng, args.window)
    allc = list(range(len(CHANNELS)))
    W = args.window
    print(f"data: train {Xtr.shape}, test {Xte.shape}, classes {CLASSES}")

    print("\n[1] patch length x number of bins   (test accuracy %, mean over seeds)")
    print(f"{'patch':>8s} {'bins':>5s} {'test acc':>10s} {'positions':>10s} {'time/model':>11s}")
    for P in (W, args.patch):
        for nb in (2, args.bins):
            t0 = time.time()
            accs = [train_eval(args, Xtr, ytr, Xte, yte, P, nb, allc, args.seed + k)[1]
                    for k in range(args.seeds)]
            dt = (time.time() - t0) / args.seeds
            print(f"{P:8d} {nb:5d} {np.mean(accs):9.2f}% {W - P + 1:10d} {dt:10.1f}s")

    print(f"\n[2] best-config model (patch={args.patch}, bins={args.bins}), per-epoch curve")
    model = TimeSeriesCTM(len(CLASSES), args.clauses, args.T, args.s, args.patch,
                          args.bins, seed=args.seed, use_position=args.position)
    model.fit(Xtr, ytr, epochs=args.epochs, X_val=Xte, y_val=yte)
    print("\n    confusion matrix on test set:")
    confusion(model, Xte, yte, CLASSES)
    size_ta = model.states.size
    print(f"\n    model size: {size_ta} automata = {size_ta / 1024:.0f} KB (1 byte each); "
          f"inference only (1 bit each) = {size_ta / 8 / 1024:.1f} KB")
    print("\n    example clauses (positive polarity = votes FOR the class):")
    for c in (0, 4):
        for j in (0, 1):
            print(f"    {CLASSES[c]:>5s} clause {j}: {model.describe_clause(c, j, CHANNELS)}")
    if args.plot:
        plot_templates(model, args.plot)

    print("\n[3] channel ablation   (one model per subset, same hyper-parameters)")
    subsets = [("all 4 channels", [0, 1, 2, 3]), ("acc_xyz only", [0, 1, 2]),
               ("gyro only", [3]), ("acc_x only", [0]), ("acc_y only", [1]),
               ("acc_z only", [2]), ("acc_y + acc_z", [1, 2])]
    if args.quick:
        subsets = subsets[:4]
    print(f"{'channels':<18s} {'test acc':>9s}   sit recall / stand recall")
    for name, ch in subsets:
        m, acc = train_eval(args, Xtr, ytr, Xte, yte, args.patch, args.bins, ch, args.seed)
        pred = m.predict(Xte[:, ch])
        rec = lambda k: (pred[yte == k] == k).mean() * 100
        print(f"{name:<18s} {acc:8.2f}%   {rec(2):5.1f}% / {rec(3):5.1f}%")


if __name__ == "__main__":
    main()

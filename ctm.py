#!/usr/bin/env python3
"""
A from-scratch Convolutional Tsetlin Machine (CTM) in plain NumPy,
applied to the 2D Noisy XOR toy problem from the cair tutorial.

Written for readability and my learning purposes, not for speed.

Run:  python ctm.py
      python ctm.py --epochs 30 --clauses 20 --T 10 --s 3.0 --label-noise 0.1
"""

import argparse
import numpy as np


HORIZONTAL = [np.array([[1, 1], [0, 0]]), np.array([[0, 0], [1, 1]])]  # class 0
DIAGONAL = [np.array([[1, 0], [0, 1]]), np.array([[0, 1], [1, 0]])]    # class 1


def make_noisy_xor(n, rng, label_noise=0.0):
    """Random 3x3 images; the upper-right 2x2 patch encodes the class."""
    X = rng.integers(0, 2, size=(n, 3, 3))
    y = rng.integers(0, 2, size=n)
    for i in range(n):
        pool = DIAGONAL if y[i] == 1 else HORIZONTAL
        X[i, 0:2, 1:3] = pool[rng.integers(0, 2)]
    if label_noise > 0:
        flip = rng.random(n) < label_noise
        y = np.where(flip, 1 - y, y)
    return X, y


class ConvolutionalTsetlinMachine:
    def __init__(self, n_clauses=20, T=10, s=3.0, patch_shape=(2, 2),
                 n_states=100, seed=0):
        assert n_clauses % 2 == 0, "need equal numbers of +/- clauses"
        self.C = n_clauses
        self.T = T
        self.s = s
        self.patch_shape = patch_shape
        self.N = n_states             
        self.rng = np.random.default_rng(seed)
        self.polarity = np.array([1] * (n_clauses // 2) + [-1] * (n_clauses // 2))
        self.states = None             

    def _feature_names(self, H, W):
        fh, fw = self.patch_shape
        names = [f"p({c},{r})" for r in range(fh) for c in range(fw)]
        names += [f"x>{k}" for k in range(W - fw)]   # thermometer: column of patch
        names += [f"y>{k}" for k in range(H - fh)]   # thermometer: row of patch
        return names

    def _patches(self, X):
        """(N,H,W) images -> (N,P,2F) literals: patch bits + position bits,
        followed by their negations."""
        n, H, W = X.shape
        fh, fw = self.patch_shape
        out = []
        for y0 in range(H - fh + 1):
            for x0 in range(W - fw + 1):
                bits = X[:, y0:y0 + fh, x0:x0 + fw].reshape(n, -1)
                xpos = np.tile([x0 > k for k in range(W - fw)], (n, 1))
                ypos = np.tile([y0 > k for k in range(H - fh)], (n, 1))
                feats = np.concatenate([bits, xpos, ypos], axis=1).astype(np.uint8)
                out.append(np.concatenate([feats, 1 - feats], axis=1))
        return np.stack(out, axis=1)            

    def _evaluate(self, L, learning):
        """L: (P,2F) literals of one image.
        Returns (include mask, per-patch match (C,P), clause outputs (C,))."""
        include = self.states > self.N                    
        violated = (include[:, None, :] & (L[None, :, :] == 0)).any(axis=2)
        match = ~violated                                 
        out = match.any(axis=1)                                  
        if not learning:
            out &= include.any(axis=1)
        return include, match, out

    def _class_sum(self, out):
        return int((out * self.polarity).sum())

    def predict(self, X):
        P = self._patches(X)
        preds = []
        for L in P:
            _, _, out = self._evaluate(L, learning=False)
            preds.append(1 if self._class_sum(out) >= 0 else 0)
        return np.array(preds)

    def _update(self, L, y):
        C, T, s, rng = self.C, self.T, self.s, self.rng
        include, match, out = self._evaluate(L, learning=True)
        v = max(-T, min(T, self._class_sum(out)))
        p = (T - v) / (2 * T) if y == 1 else (T + v) / (2 * T)
        active = rng.random(C) < p
        pos, neg = self.polarity == 1, self.polarity == -1
        if y == 1:
            type1, type2 = active & pos, active & neg
        else:
            type1, type2 = active & neg, active & pos  
        r_patch = rng.random(match.shape)
        r_patch[~match] = -1.0
        chosen = r_patch.argmax(axis=1)                  
        lit = L[chosen]                                  
        r = rng.random(self.states.shape)
        fired = out[:, None]
        ia = type1[:, None] & fired
        up_ia = ia & (lit == 1) & (r < (s - 1) / s)     
        down_ia = ia & (lit == 0) & (r < 1 / s)         
        ib = type1[:, None] & ~fired
        down_ib = ib & (r < 1 / s)
        ii = type2[:, None] & fired
        up_ii = ii & (lit == 0) & ~include

        self.states += up_ia.astype(int) + up_ii.astype(int)
        self.states -= down_ia.astype(int) + down_ib.astype(int)
        np.clip(self.states, 1, 2 * self.N, out=self.states)

    def fit(self, X, y, epochs=20, X_test=None, y_test=None, verbose=True):
        n, H, W = X.shape
        P = self._patches(X)
        self._names = self._feature_names(H, W)
        F2 = P.shape[2]
        if self.states is None:
            self.states = self.rng.choice([self.N, self.N + 1], size=(self.C, F2))
        for epoch in range(1, epochs + 1):
            for i in self.rng.permutation(n):
                self._update(P[i], y[i])
            if verbose and X_test is not None:
                tr = (self.predict(X) == y).mean() * 100
                te = (self.predict(X_test) == y_test).mean() * 100
                print(f"epoch {epoch:3d}   train {tr:6.2f}%   test {te:6.2f}%")
        return self

    def describe_clauses(self):
        """Print each clause as a readable logical formula."""
        names = self._names
        lits = names + [f"NOT {n}" for n in names]
        include = self.states > self.N
        for j in range(self.C):
            sign = "+" if self.polarity[j] == 1 else "-"
            terms = [lits[k] for k in np.flatnonzero(include[j])]
            body = " AND ".join(terms) if terms else "(empty)"
            print(f"  clause {j:2d} [{sign}]: {body}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--clauses", type=int, default=20)
    ap.add_argument("--T", type=int, default=10)
    ap.add_argument("--s", type=float, default=3.0)
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-test", type=int, default=2000)
    ap.add_argument("--label-noise", type=float, default=0.0,
                    help="fraction of TRAINING labels flipped")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    Xtr, ytr = make_noisy_xor(a.n_train, rng, a.label_noise)
    Xte, yte = make_noisy_xor(a.n_test, rng, 0.0)

    ctm = ConvolutionalTsetlinMachine(n_clauses=a.clauses, T=a.T, s=a.s,
                                      seed=a.seed)
    ctm.fit(Xtr, ytr, epochs=a.epochs, X_test=Xte, y_test=yte)

    print("\nLearned clauses (+ votes for class 1, - votes for class 0):")
    ctm.describe_clauses()
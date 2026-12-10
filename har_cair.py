#!/usr/bin/env python3
"""
Train the paper's own library, pyTsetlinMachineParallel 0.2.1
(MultiClassConvolutionalTsetlinMachine2D), on UCI-HAR with the paper's settings.

The library is built from its PyPI source into third_party/ (see README):
    third_party/pyTsetlinMachineParallel-0.2.1/libTM.dll

The input is given as the paper describes it: X of shape (N, 9 channels, 128 steps,
B bits) and patch_dim = (9, patch). Booleanization is the same as in har_ctm.py.

    python har_cair.py --patch 114 --bins 5 --epochs 1000
    python har_cair.py --patch 114 --bins 5 --epochs 1000 --shuffle
"""

import argparse
import json
import os
import sys
import time

import numpy as np

from uci_har import CHANNELS, CLASSES, Booleanizer, load_uci_har

HERE = os.path.dirname(os.path.abspath(__file__))
LIB_DIR = os.path.join(HERE, "third_party", "pyTsetlinMachineParallel-0.2.1")
sys.path.insert(0, LIB_DIR)
from pyTsetlinMachineParallel.tm import MultiClassConvolutionalTsetlinMachine2D  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clauses", type=int, default=100)
    p.add_argument("--T", type=int, default=9)
    p.add_argument("--s", type=float, default=3.75)
    p.add_argument("--patch", type=int, default=114)
    p.add_argument("--bins", type=int, default=5)
    p.add_argument("--method", default="auto",
                   choices=["auto", "mean", "median", "quantile", "quantile_paper",
                            "uniform", "kmeans"])
    p.add_argument("--epochs", type=int, default=1000)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--shuffle", action="store_true",
                   help="shuffle the training set every epoch (the library itself does not)")
    p.add_argument("--seed", type=int, default=0, help="only used by --shuffle")
    p.add_argument("--tag", default="", help="suffix for the result file name")
    a = p.parse_args()

    (Xtr, ytr, _), (Xte, yte, _) = load_uci_har()
    boo = Booleanizer(a.bins, a.method).fit(Xtr)
    # Booleanizer gives (N, W, C, B); the paper's input is (N, C, W, B)
    Btr = np.ascontiguousarray(boo.transform(Xtr).transpose(0, 2, 1, 3)).astype(np.uint32)
    Bte = np.ascontiguousarray(boo.transform(Xte).transpose(0, 2, 1, 3)).astype(np.uint32)
    C = Btr.shape[1]
    print(f"input {Btr.shape}, patch ({C}, {a.patch}), C={a.clauses} T={a.T} s={a.s}, "
          f"{a.bins} bins ({boo.method}), threads={os.environ.get('OMP_NUM_THREADS', 'all')}, "
          f"shuffle={a.shuffle}", flush=True)

    tm = MultiClassConvolutionalTsetlinMachine2D(a.clauses, a.T, a.s, (C, a.patch),
                                                 boost_true_positive_feedback=1,
                                                 number_of_state_bits=8)
    rng = np.random.default_rng(a.seed)
    curve, t_train = [], 0.0
    for ep in range(1, a.epochs + 1):
        if a.shuffle:
            o = rng.permutation(len(ytr))
            X, y = Btr[o], ytr[o]
        else:
            X, y = Btr, ytr
        t0 = time.perf_counter()
        tm.fit(X, y, epochs=1, incremental=True)
        t_train += time.perf_counter() - t0
        if ep % a.eval_every == 0 or ep == a.epochs:
            tr = float((tm.predict(Btr) == ytr).mean() * 100)
            te = float((tm.predict(Bte) == yte).mean() * 100)
            curve.append((ep, tr, te))
            print(f"  epoch {ep:5d}  train {tr:6.2f}%  test {te:6.2f}%  ({t_train:7.1f}s)",
                  flush=True)

    t0 = time.perf_counter()
    pred = tm.predict(Bte)
    t_inf = time.perf_counter() - t0
    cm = np.zeros((len(CLASSES), len(CLASSES)), int)
    np.add.at(cm, (yte, pred), 1)
    class_acc = (np.diag(cm) / cm.sum(1) * 100).tolist()
    best = max(curve, key=lambda c: c[2])
    res = dict(args=vars(a), acc=curve[-1][2], train_acc=curve[-1][1],
               best_test=best[2], best_epoch=best[0], class_acc=class_acc,
               confusion=cm.tolist(), train_time_s=t_train,
               throughput_ops=len(yte) / t_inf, curve=curve)
    print(f"\n  final test {res['acc']:.2f}%  (train {res['train_acc']:.2f}%), "
          f"best test {best[2]:.2f}% at epoch {best[0]}")
    for name, acc in zip(CLASSES, class_acc):
        print(f"     {name:20s} {acc:6.2f}%")
    print(f"  training time {t_train:.0f} s, inference {res['throughput_ops']:.0f} samples/s")

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    name = (f"cair_p{a.patch}_b{a.bins}_C{a.clauses}_T{a.T}_s{a.s}_e{a.epochs}"
            + ("" if a.method == "auto" else f"_{a.method}")
            + ("_shuffle" if a.shuffle else "") + (f"_{a.tag}" if a.tag else "") + ".json")
    with open(os.path.join(HERE, "results", name), "w") as f:
        json.dump(res, f, indent=1)
    print(f"  results saved to results/{name}")


if __name__ == "__main__":
    main()

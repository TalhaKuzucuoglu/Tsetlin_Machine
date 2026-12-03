#!/usr/bin/env python3
"""
Figures for the UCI-HAR CTM reproduction (paper Figs. 3-7, Table 4).

  raw_signals.png        one raw window per activity                  (Fig. 3)
  booleanized.png        the same windows, 1 threshold (mean)         (Fig. 4)
  clauses.png            most discriminative positive clause / class  (Fig. 5)
  class_templates.png    literal-inclusion frequency per class        (Fig. 6)
  confusion.png          test confusion matrix of the model's run     (Table 4)
  learning_curve.png     train / test accuracy over epochs
  modality.png           test accuracy of the 25 channel subsets      (Fig. 7 / Table 5)

Usage:  python har_ctm.py plot --model models/best_p114_b5.npz
"""

import glob
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ctm_fast import ConvTsetlinMachine1D  # noqa: E402
from uci_har import CHANNELS, CLASSES, Booleanizer, load_uci_har  # noqa: E402

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE = "#2a78d6", "#eb6834"          # series 1 / series 2
plt.rcParams.update({"font.size": 8, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.titlecolor": INK, "axes.spines.top": False,
                     "axes.spines.right": False})
CH_COLORS = {"body_acc": BLUE, "body_gyro": "#e34948", "total_acc": "#008300"}
CH_STYLE = {"x": "-", "y": "--", "z": ":"}


def _one_per_class(y):
    return [int(np.flatnonzero(y == m)[0]) for m in range(len(CLASSES))]


def fig_raw_and_bool(out_dir):
    (Xtr, ytr, _), _ = load_uci_har()
    idx = _one_per_class(ytr)
    fig, axes = plt.subplots(6, 1, figsize=(9, 10), sharex=True)
    for ax, i, name in zip(axes, idx, CLASSES):
        for c, ch in enumerate(CHANNELS):
            sensor, axis = ch.rsplit("_", 1)
            ax.plot(Xtr[i, c], color=CH_COLORS[sensor], ls=CH_STYLE[axis], lw=1.2, label=ch)
        ax.set_ylabel(name, fontsize=7)
        ax.grid(color=GRID, lw=0.5)
    axes[0].legend(ncol=3, fontsize=6, frameon=False, loc="upper right")
    axes[-1].set_xlabel("time step (50 Hz)")
    fig.suptitle("Raw UCI-HAR inertial signals, one window per activity")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(out_dir, "raw_signals.png"), dpi=140)
    plt.close(fig)

    bits = Booleanizer(2, "mean").fit(Xtr).transform(Xtr[idx])[..., 0]   # (6, W, C)
    fig, axes = plt.subplots(6, 1, figsize=(9, 8), sharex=True)
    cmap = matplotlib.colors.ListedColormap(["#e34948", BLUE])
    for ax, b, name in zip(axes, bits, CLASSES):
        ax.imshow(b.T, aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        ax.set_yticks(range(len(CHANNELS)))
        ax.set_yticklabels(CHANNELS, fontsize=5)
        ax.set_title(name, fontsize=7, loc="left")
    axes[-1].set_xlabel("time step")
    fig.suptitle("Booleanized signals (1 threshold = training mean): blue True (x > θ), "
                 "red False")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(out_dir, "booleanized.png"), dpi=140)
    plt.close(fig)


def _literal_image(pos, neg):
    """pos/neg in [0,1], shape (C, P) -> RGB image: blue = x > θ, red = x <= θ."""
    blue = np.array([0.16, 0.47, 0.84])
    red = np.array([0.89, 0.29, 0.28])
    img = np.ones(pos.shape + (3,))
    img -= pos[..., None] * (1 - blue)
    img -= neg[..., None] * (1 - red)
    return np.clip(img, 0, 1)


def _load(model_path):
    tm, extra = ConvTsetlinMachine1D.load(model_path)
    channels = [str(c) for c in extra["channels"]]
    boo = Booleanizer(int(extra["bins"]), "quantile", str(extra["encoding"]))
    boo.theta = extra["theta"]
    return tm, boo, channels


def fig_clauses(tm, boo, channels, out_dir):
    """Per class, the positive clause with the largest (TPR - FPR) on the training set."""
    (Xtr, ytr, _), _ = load_uci_har()
    idx = [CHANNELS.index(c) for c in channels]
    out = tm.clause_outputs(tm.encode(boo.transform(Xtr[:, idx])))   # (N, M, K)
    pos_inc, neg_inc = tm.patch_literals()                            # (M, K, P, C, B)
    half = tm.K // 2
    fig, axes = plt.subplots(tm.M, 1, figsize=(9, 1.2 + 0.17 * len(channels) * tm.M),
                             sharex=True)
    for m, ax in enumerate(axes):
        tpr = out[ytr == m, m, :half].mean(0)
        fpr = out[ytr != m, m, :half].mean(0)
        j = int(np.argmax(tpr - fpr))
        img = _literal_image(pos_inc[m, j].mean(-1).T, neg_inc[m, j].mean(-1).T)
        ax.imshow(img, aspect="auto", interpolation="nearest")
        ax.set_yticks(range(len(channels)))
        ax.set_yticklabels(channels, fontsize=5)
        n_lit = int(pos_inc[m, j].sum() + neg_inc[m, j].sum())
        ax.set_title(f"{CLASSES[m]} — clause {j}: {n_lit} literals, fires on "
                     f"{tpr[j] * 100:.0f}% of its class vs {fpr[j] * 100:.1f}% of others",
                     fontsize=7, loc="left")
    axes[-1].set_xlabel("time step inside the patch")
    fig.suptitle("Learned clauses (blue: x > θ required, red: x ≤ θ required, white: ignored;"
                 " colour depth = share of thresholds)", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(out_dir, "clauses.png"), dpi=140)
    plt.close(fig)


def fig_templates(tm, channels, out_dir):
    pos_inc, neg_inc = tm.patch_literals()
    half = tm.K // 2
    pos = pos_inc[:, :half].mean(axis=(1, 4))        # (M, P, C) share of + clauses
    neg = neg_inc[:, :half].mean(axis=(1, 4))
    top = max(pos.max(), neg.max(), 1e-9)
    fig, axes = plt.subplots(2 * tm.M, 1, figsize=(9, 1.2 + 0.16 * len(channels) * 2 * tm.M),
                             sharex=True)
    for m in range(tm.M):
        for k, (arr, cmap, lab) in enumerate([(pos, "Blues", "x > θ"),
                                              (neg, "Reds", "x ≤ θ (negated)")]):
            ax = axes[2 * m + k]
            im = ax.imshow(arr[m].T, aspect="auto", cmap=cmap, vmin=0, vmax=top,
                           interpolation="nearest")
            ax.set_yticks(range(len(channels)))
            ax.set_yticklabels(channels, fontsize=5)
            ax.set_title(f"{CLASSES[m]}: {lab}", fontsize=7, loc="left")
            fig.colorbar(im, ax=ax, pad=0.01, fraction=0.02)
    axes[-1].set_xlabel("time step inside the patch")
    fig.suptitle("Class templates: share of positive-polarity clauses including each literal",
                 fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(out_dir, "class_templates.png"), dpi=130)
    plt.close(fig)


def fig_confusion_and_curve(result_json, out_dir):
    with open(result_json) as f:
        R = json.load(f)
    run = max(R["runs"], key=lambda r: r["acc"])
    cm = np.array(run["confusion"])
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for a in range(len(CLASSES)):
        for b in range(len(CLASSES)):
            frac = cm[a, b] / cm[a].sum()
            ax.text(b, a, cm[a, b], ha="center", va="center", fontsize=7,
                    color="white" if frac > 0.6 else INK)
    short = ["WALK", "UP", "DOWN", "SIT", "STAND", "LAY"]
    ax.set_xticks(range(6), short)
    ax.set_yticks(range(6), short)
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title(f"Test confusion matrix ({run['acc']:.2f} % accuracy)", loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion.png"), dpi=150)
    plt.close(fig)

    if run.get("curve"):
        ep, tr, te = np.array(run["curve"]).T
        fig, ax = plt.subplots(figsize=(6.5, 3.4))
        ax.plot(ep, tr, color=BLUE, lw=2, label="train")
        ax.plot(ep, te, color=ORANGE, lw=2, label="test")
        ax.text(ep[-1], tr[-1] + 0.4, f" train {tr[-1]:.2f}%", color=INK2, fontsize=7,
                ha="right", va="bottom")
        ax.text(ep[-1], te[-1] - 0.4, f" test {te[-1]:.2f}%", color=INK2, fontsize=7,
                ha="right", va="top")
        ax.set_xlabel("epoch")
        ax.set_ylabel("accuracy, %")
        ax.grid(color=GRID, lw=0.5)
        ax.legend(frameon=False, loc="center left")
        ax.set_title("CTM learning curve on UCI-HAR", loc="left")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "learning_curve.png"), dpi=150)
        plt.close(fig)


def fig_modality(modality_json, out_dir):
    with open(modality_json) as f:
        rows = json.load(f)["rows"]
    items = sorted(rows.items(), key=lambda kv: np.mean(kv[1]["acc"]))
    names = [k for k, _ in items]
    acc = [np.mean(v["acc"]) for _, v in items]
    fig, ax = plt.subplots(figsize=(7, 0.25 * len(items) + 1))
    ax.barh(range(len(items)), acc, color=BLUE, height=0.7)
    for k, v in enumerate(acc):
        ax.text(v + 0.5, k, f"{v:.2f}", va="center", fontsize=6, color=INK2)
    ax.set_yticks(range(len(items)), names, fontsize=6)
    ax.set_xlim(0, 100)
    ax.set_xlabel("test accuracy, %")
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_title("Test accuracy per sensor / axis subset", loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "modality.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def make_all(model_path, out_dir, results_dir):
    os.makedirs(out_dir, exist_ok=True)
    fig_raw_and_bool(out_dir)
    tm, boo, channels = _load(model_path)
    fig_clauses(tm, boo, channels, out_dir)
    fig_templates(tm, channels, out_dir)
    # result file of the same configuration (written by `har_ctm.py run`)
    stem = os.path.splitext(os.path.basename(model_path))[0]
    cands = [os.path.join(results_dir, stem + ".json")]
    cands += sorted(glob.glob(os.path.join(results_dir, f"p{tm.patch_len}_b{tm.B + 1}_*_all.json")),
                    key=os.path.getmtime, reverse=True)
    for c in cands:
        if os.path.exists(c):
            fig_confusion_and_curve(c, out_dir)
            break
    mods = sorted(glob.glob(os.path.join(results_dir, "modality_e*.json")),
                  key=os.path.getmtime)
    if mods:
        fig_modality(mods[-1], out_dir)
    print(f"figures written to {out_dir}")

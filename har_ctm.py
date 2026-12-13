#!/usr/bin/env python3
"""
Full-scale reproduction of
  Tarasyuk et al., "Sensor-Modality-Aware Human Activity Recognition with the
  Convolutional Tsetlin Machine", Sensors 2026, 26, 4482
on the real UCI-HAR raw inertial signals (9 x 128, 7352 train / 2947 test).

Sub-commands (every one accepts the common hyper-parameter flags below):

  run       one configuration, --runs independent runs        (Tables 3 & 4)
            python har_ctm.py run --patch 114 --bins 5 --epochs 1000 --runs 5
  table2    patch {128,114} x bins {2,5}                       (Table 2)
            python har_ctm.py table2 --epochs 1000 --runs 5
  modality  25 sensor / axis subsets, 1 threshold, patch 114   (Tables 5 & 6, Fig. 7)
            python har_ctm.py modality --epochs 1000
  tune      two-stage grid search on a subject-disjoint 80/20 validation split
            stage 1: T and s (full 128 patch, 1 threshold); stage 2: patch x bins
            python har_ctm.py tune --epochs 200
  plot      figures from a saved model / result files            (Figs. 3-7)
            python har_ctm.py plot --model models/best.npz

Paper defaults: C = 100 clauses per class, T = 9, s = 3.75, 256 TA states,
quantile thresholds + thermometer encoding, 1000 epochs.
"""

import argparse
import itertools
import json
import os
import time

import numpy as np

from ctm_fast import ConvTsetlinMachine1D
from uci_har import CHANNELS, CLASSES, HERE, Booleanizer, load_uci_har, subject_split

RESULTS = os.path.join(HERE, "results")
MODELS = os.path.join(HERE, "models")
FIGURES = os.path.join(HERE, "figures")


# ----------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------
def metrics(y, pred, M):
    cm = np.zeros((M, M), np.int64)
    np.add.at(cm, (y, pred), 1)
    tp = np.diag(cm).astype(float)
    support = cm.sum(1)
    prec = np.divide(tp, cm.sum(0), out=np.zeros(M), where=cm.sum(0) > 0)
    rec = np.divide(tp, support, out=np.zeros(M), where=support > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(M), where=(prec + rec) > 0)
    w = support / support.sum()
    return {"acc": float(tp.sum() / cm.sum() * 100),
            "class_acc": (rec * 100).tolist(),          # per-activity accuracy = recall
            "class_f1": (f1 * 100).tolist(),
            "precision_w": float((prec * w).sum() * 100),
            "recall_w": float((rec * w).sum() * 100),
            "f1_w": float((f1 * w).sum() * 100),
            "f1_macro": float(f1.mean() * 100),
            "confusion": cm.tolist()}


def mean_std(vals):
    vals = np.asarray(vals, float)
    return f"{vals.mean():6.2f} ± {vals.std():.2f}" if len(vals) > 1 else f"{vals.mean():6.2f}"


# ----------------------------------------------------------------------------
# one training run
# ----------------------------------------------------------------------------
def config_from_args(a, **over):
    cfg = dict(channels=list(CHANNELS), bins=a.bins, method=a.method, encoding=a.encoding,
               patch=a.patch, clauses=a.clauses, T=a.T, s=a.s, state_bits=a.state_bits,
               boost=not a.no_boost, position=not a.no_position, epochs=a.epochs,
               layout=a.layout)
    cfg.update(over)
    return cfg


def apply_layout(bits, layout):
    """(N, W, C, B) time-major bits -> the grid the CTM slides over.

    'time': slide along time, the patch covers all channels (as the paper describes).
    'cair': what pyTsetlinMachineParallel's MultiClassConvolutionalTsetlinMachine2D
            sees when given X of shape (N, C, W, B) with patch_dim=(C, P): its C code
            reads the flattened array as (W, C, B), so the channel-major sequence of
            C*W samples is re-cut into W rows of C values and the patch slides along
            those rows (Tools.c, tm_encode).
    'circ9': control for 'cair' without channel mixing. Each row holds 9 consecutive
            time steps of all channels; time wraps around circularly, giving
            2 * (W // 9) = 28 rows. With --patch 14 a patch covers 126 time steps of
            every channel, and its 15 positions shift it by 0, 9, ..., 126 steps, the
            same shift range as 'cair', but a literal always stays in its own channel.
    """
    if layout == "time":
        return bits
    if layout == "cair":
        N, W, C, B = bits.shape
        return np.ascontiguousarray(bits.transpose(0, 2, 1, 3)).reshape(N, W, C, B)
    if layout == "circ9":
        N, W, C, B = bits.shape
        S = 9
        R = 2 * (W // S)
        t = np.arange(R * S) % W
        return np.ascontiguousarray(bits[:, t]).reshape(N, R, S * C, B)
    raise ValueError(layout)


def cfg_name(cfg):
    ch = "all" if len(cfg["channels"]) == len(CHANNELS) else "+".join(cfg["channels"])
    return (f"p{cfg['patch']}_b{cfg['bins']}_C{cfg['clauses']}_T{cfg['T']}_s{cfg['s']}"
            f"_e{cfg['epochs']}_{ch}"
            + ("" if cfg["method"] == "auto" else f"_{cfg['method']}")
            + ("" if cfg.get("layout", "time") == "time" else f"_{cfg['layout']}"))


def train_eval(cfg, data, seed, eval_every=0, verbose=True, eval_set="test"):
    """Train one CTM; returns (metrics dict, model, booleanizer)."""
    (Xtr, ytr), (Xev, yev) = data
    idx = [CHANNELS.index(c) for c in cfg["channels"]]
    Xtr, Xev = Xtr[:, idx], Xev[:, idx]
    boo = Booleanizer(cfg["bins"], cfg["method"], cfg["encoding"]).fit(Xtr)
    tm = ConvTsetlinMachine1D(len(CLASSES), cfg["clauses"], cfg["T"], cfg["s"], cfg["patch"],
                              cfg["state_bits"], cfg["boost"], cfg["position"], seed=seed)
    layout = cfg.get("layout", "time")
    Ptr = tm.encode(apply_layout(boo.transform(Xtr), layout))
    Pev = tm.encode(apply_layout(boo.transform(Xev), layout))

    curve, t_train = [], 0.0
    for ep in range(1, cfg["epochs"] + 1):
        t0 = time.perf_counter()
        tm.fit_epoch(Ptr, ytr)
        t_train += time.perf_counter() - t0
        if eval_every and (ep % eval_every == 0 or ep == cfg["epochs"]):
            tr = (tm.predict(Ptr) == ytr).mean() * 100
            ev = (tm.predict(Pev) == yev).mean() * 100
            curve.append((ep, tr, ev))
            if verbose:
                print(f"      epoch {ep:5d}  train {tr:6.2f}%  {eval_set} {ev:6.2f}%"
                      f"  ({t_train:7.1f}s)", flush=True)

    tm.predict(Pev[:8])                                  # warm-up (JIT already compiled)
    t0 = time.perf_counter()
    pred = tm.predict(Pev)
    t_inf = time.perf_counter() - t0
    res = metrics(yev, pred, len(CLASSES))
    res["train_acc"] = float((tm.predict(Ptr) == ytr).mean() * 100)
    n_ta = tm.n_automata()
    res.update(seed=seed, train_time_s=t_train, throughput_ops=len(yev) / t_inf,
               n_automata=n_ta, train_size_kb=n_ta / 1024, deploy_size_kb=n_ta / 8 / 1024,
               n_features=tm.F, n_positions=tm.npos, curve=curve)
    return res, tm, boo


def get_data(a, validation=False):
    (Xtr, ytr, subj), (Xte, yte, _) = load_uci_har()
    if validation:
        tr, va = subject_split(subj, 0.2, seed=a.split_seed)
        return ((Xtr[tr], ytr[tr]), (Xtr[va], ytr[va]))
    return ((Xtr, ytr), (Xte, yte))


def run_config(cfg, data, a, label=None, save_model=None, eval_set="test"):
    """--runs independent runs of one configuration; returns list of results."""
    runs, best = [], None
    for r in range(a.runs):
        seed = a.seed + r
        print(f"  [{label or cfg_name(cfg)}] run {r + 1}/{a.runs} (seed {seed})", flush=True)
        res, tm, boo = train_eval(cfg, data, seed, a.eval_every, not a.quiet, eval_set)
        print(f"      -> train {res['train_acc']:6.2f}%  {eval_set} {res['acc']:6.2f}%  "
              f"F1w {res['f1_w']:6.2f}  time {res['train_time_s']:.0f}s", flush=True)
        runs.append(res)
        if save_model and (best is None or res["acc"] > best):
            best = res["acc"]
            tm.save(save_model, theta=boo.theta, channels=np.array(cfg["channels"]),
                    bins=boo.n_bins, encoding=np.array(boo.encoding))
    return runs


def summarize(runs):
    keys = ["train_acc", "acc", "precision_w", "recall_w", "f1_w", "train_time_s",
            "throughput_ops"]
    out = {k: [r[k] for r in runs] for k in keys}
    out["class_acc"] = np.array([r["class_acc"] for r in runs]).tolist()
    out["class_f1"] = np.array([r["class_f1"] for r in runs]).tolist()
    out["train_size_kb"] = runs[0]["train_size_kb"]
    out["deploy_size_kb"] = runs[0]["deploy_size_kb"]
    return out


def print_confusion(cm, title):
    print(f"\n  {title}  (rows = actual, columns = predicted)")
    print(" " * 22 + "".join(f"{k:>6d}" for k in range(len(CLASSES))))
    for k, row in enumerate(cm):
        print(f"  {k} {CLASSES[k]:<19s}" + "".join(f"{v:6d}" for v in row))


def save_json(obj, name):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
    print(f"\n  results saved to {os.path.relpath(path, HERE)}")
    return path


# ----------------------------------------------------------------------------
# sub-commands
# ----------------------------------------------------------------------------
def cmd_run(a):
    cfg = config_from_args(a, channels=a.channels or list(CHANNELS))
    os.makedirs(MODELS, exist_ok=True)
    model_path = a.save or os.path.join(MODELS, cfg_name(cfg) + ".npz")
    data = get_data(a, a.validation)
    ev = "val" if a.validation else "test"
    runs = run_config(cfg, data, a, save_model=model_path, eval_set=ev)
    S = summarize(runs)
    print(f"\n  ==== {cfg_name(cfg)}  ({a.runs} run(s)) ====")
    print(f"  train accuracy   {mean_std(S['train_acc'])} %")
    print(f"  {ev} accuracy    {mean_std(S['acc'])} %")
    for k, c in enumerate(CLASSES):
        print(f"     {c:<20s} {mean_std([r[k] for r in S['class_acc']])} %")
    print(f"  precision / recall / F1 (weighted): {np.mean(S['precision_w']):.2f} / "
          f"{np.mean(S['recall_w']):.2f} / {np.mean(S['f1_w']):.2f}")
    print(f"  training time    {np.mean(S['train_time_s']):.0f} s for {a.epochs} epochs")
    print(f"  inference        {np.mean(S['throughput_ops']):.0f} samples/s")
    print(f"  model size       {S['train_size_kb']:.0f} KB trainable (1 byte/TA), "
          f"{S['deploy_size_kb']:.0f} KB deployable (1 bit/TA)")
    best = max(runs, key=lambda r: r["acc"])
    print_confusion(best["confusion"], f"confusion matrix of best run ({best['acc']:.2f} %)")
    print(f"\n  best model saved to {os.path.relpath(model_path, HERE)}")
    save_json({"config": cfg, "summary": S, "runs": runs}, cfg_name(cfg) + ".json")


def cmd_table2(a):
    data = get_data(a)
    table = {}
    for patch, bins in itertools.product(a.patches, a.bins_list):
        cfg = config_from_args(a, patch=patch, bins=bins)
        save = os.path.join(MODELS, cfg_name(cfg) + ".npz")
        os.makedirs(MODELS, exist_ok=True)
        table[f"9x{patch}/{bins}bins"] = summarize(
            run_config(cfg, data, a, label=f"9x{patch}, {bins} bins", save_model=save))
        save_json({"args": vars(a), "table": table}, f"table2_e{a.epochs}.json")

    cols = list(table)
    print(f"\n  Table 2 — CTM (C={a.clauses}, T={a.T}, s={a.s}), {a.epochs} epochs, "
          f"{a.runs} run(s)")
    print(f"  {'':28s}" + "".join(f"{c:>18s}" for c in cols))
    rows = [("Train accuracy, %", lambda S: mean_std(S["train_acc"])),
            ("Test accuracy, %", lambda S: mean_std(S["acc"]))]
    rows += [(f"   {c}", (lambda k: lambda S: mean_std([r[k] for r in S["class_acc"]]))(k))
             for k, c in enumerate(CLASSES)]
    rows += [("Train time, s", lambda S: f"{np.mean(S['train_time_s']):.0f}"),
             ("Inference, ops/s", lambda S: f"{np.mean(S['throughput_ops']):.0f}"),
             ("Train model size, KB", lambda S: f"{S['train_size_kb']:.0f}"),
             ("Deploy model size, KB", lambda S: f"{S['deploy_size_kb']:.0f}")]
    for name, fn in rows:
        print(f"  {name:28s}" + "".join(f"{fn(table[c]):>18s}" for c in cols))


def modality_subsets():
    """The 25 channel combinations of Table 5: 9 single channels, 9 axis pairs,
    3 full sensors, 3 sensor pairs and all 9 channels."""
    sensors = {"body_acc": "body_acc", "body_gyro": "body_gyro", "total_acc": "total_acc"}
    subsets = {}
    for s in sensors:
        for r in (1, 2, 3):
            for axes in itertools.combinations("xyz", r):
                subsets[f"{s}_{''.join(axes)}"] = [f"{s}_{ax}" for ax in axes]
    for s1, s2 in itertools.combinations(sensors, 2):
        subsets[f"{s1}_xyz_{s2}_xyz"] = [f"{s}_{ax}" for s in (s1, s2) for ax in "xyz"]
    subsets["body_acc_xyz_total_acc_xyz_body_gyro_xyz"] = list(CHANNELS)
    return subsets


def cmd_modality(a):
    data = get_data(a)
    subsets = modality_subsets()
    if a.only:
        subsets = {k: v for k, v in subsets.items() if k in a.only}
    rows = {}
    for name, chans in subsets.items():
        cfg = config_from_args(a, channels=chans)
        S = summarize(run_config(cfg, data, a, label=name))
        rows[name] = dict(channels=chans, **S)
        save_json({"args": vars(a), "rows": rows}, f"modality_e{a.epochs}.json")

    ranked = sorted(rows.items(), key=lambda kv: -np.mean(kv[1]["acc"]))
    print(f"\n  Table 5 — CTM per modality (patch {a.patch}, {a.bins} bins, {a.epochs} epochs)")
    print(f"  {'rank':>4s} {'combination':<42s} {'ch':>3s} {'train':>8s} {'test':>8s} "
          f"{'prec_w':>7s} {'rec_w':>7s} {'F1_w':>7s}")
    for k, (name, r) in enumerate(ranked, 1):
        print(f"  {k:4d} {name:<42s} {len(r['channels']):3d} {np.mean(r['train_acc']):8.2f} "
              f"{np.mean(r['acc']):8.2f} {np.mean(r['precision_w']):7.2f} "
              f"{np.mean(r['recall_w']):7.2f} {np.mean(r['f1_w']):7.2f}")
    print("\n  Table 6 — activity-wise F1 (%)")
    print(f"  {'combination':<42s}" + "".join(f"{c[:9]:>10s}" for c in CLASSES))
    for name, r in ranked:
        f1 = np.mean(r["class_f1"], axis=0)
        print(f"  {name:<42s}" + "".join(f"{v:10.2f}" for v in f1))


def cmd_tune(a):
    data = get_data(a, validation=True)
    C = a.clauses
    t0 = int(round(np.sqrt(C / 2)))
    T_grid = a.T_grid or list(range(max(1, t0 - 3), t0 + 4))
    log = {"stage1": {}, "stage2": {}}

    print(f"\n  Stage 1: T in {T_grid}, s grid, full patch, 1 threshold (validation split)")
    for T in T_grid:
        s_max = (C - 2 * T) / T
        s_grid = a.s_grid or [float(x) for x in np.arange(1.5, s_max + 1e-9, a.s_step)]
        for s in s_grid:
            cfg = config_from_args(a, T=T, s=s, patch=128, bins=2)
            S = summarize(run_config(cfg, data, a, label=f"T={T} s={s:.2f}", eval_set="val"))
            log["stage1"][f"{T},{s}"] = float(np.mean(S["acc"]))
            save_json(log, f"tune_e{a.epochs}.json")
    bestT, bests = max(log["stage1"], key=log["stage1"].get).split(",")
    bestT, bests = int(bestT), float(bests)
    print(f"\n  best stage 1: T={bestT}, s={bests} ({log['stage1'][f'{bestT},{bests}']:.2f} %)")

    print(f"\n  Stage 2: patch in {a.patches}, bins in {a.bins_list} (T={bestT}, s={bests})")
    for patch, bins in itertools.product(a.patches, a.bins_list):
        cfg = config_from_args(a, T=bestT, s=bests, patch=patch, bins=bins)
        S = summarize(run_config(cfg, data, a, label=f"9x{patch} {bins} bins", eval_set="val"))
        log["stage2"][f"{patch},{bins}"] = float(np.mean(S["acc"]))
        save_json(log, f"tune_e{a.epochs}.json")
    best = max(log["stage2"], key=log["stage2"].get)
    print(f"\n  best stage 2: patch 9x{best.split(',')[0]}, {best.split(',')[1]} bins "
          f"({log['stage2'][best]:.2f} % validation accuracy)")


def cmd_plot(a):
    import har_plots
    har_plots.make_all(a.model, a.out or FIGURES, results_dir=RESULTS)


# ----------------------------------------------------------------------------
def main():
    common = argparse.ArgumentParser(add_help=False)
    g = common.add_argument_group("CTM / encoding")
    g.add_argument("--clauses", type=int, default=100, help="clauses per class")
    g.add_argument("--T", type=int, default=9)
    g.add_argument("--s", type=float, default=3.75)
    g.add_argument("--patch", type=int, default=114, help="patch length in time steps")
    g.add_argument("--bins", type=int, default=None,
                   help="bins per value = thresholds + 1 (default 5; 2 for modality)")
    g.add_argument("--method", default="auto",
                   choices=["auto", "mean", "median", "quantile", "quantile_paper",
                            "uniform", "kmeans"])
    g.add_argument("--encoding", default="thermometer", choices=["thermometer", "onehot"])
    g.add_argument("--layout", default="time", choices=["time", "cair", "circ9"],
                   help="input grid: 'time' (patch slides along time over all channels) or "
                        "'cair' (how pyTsetlinMachineParallel reads a (C, W) input) or "
                        "'circ9' (all channels, circular 9-step shifts; use --patch 14)")
    g.add_argument("--state-bits", type=int, default=8, help="8 -> 256 TA states")
    g.add_argument("--no-boost", action="store_true",
                   help="disable boost_true_positive_feedback")
    g.add_argument("--no-position", action="store_true",
                   help="do not append patch-position bits")
    g = common.add_argument_group("experiment")
    g.add_argument("--epochs", type=int, default=None, help="default 1000 (200 for tune)")
    g.add_argument("--runs", type=int, default=1, help="independent runs per config")
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--eval-every", type=int, default=50,
                   help="print train/test accuracy every N epochs (0 = only at the end)")
    g.add_argument("--quiet", action="store_true")
    g.add_argument("--split-seed", type=int, default=0, help="subject-disjoint val split")

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", parents=[common])
    p.add_argument("--channels", nargs="+", choices=CHANNELS)
    p.add_argument("--validation", action="store_true",
                   help="evaluate on the subject-disjoint validation split, not the test set")
    p.add_argument("--save", help="path of the .npz model file (best run)")
    p = sub.add_parser("table2", parents=[common])
    p.add_argument("--patches", type=int, nargs="+", default=[128, 114])
    p.add_argument("--bins-list", type=int, nargs="+", default=[2, 5])
    p = sub.add_parser("modality", parents=[common])
    p.add_argument("--only", nargs="+", help="subset names to run")
    p = sub.add_parser("tune", parents=[common])
    p.add_argument("--T-grid", type=int, nargs="+")
    p.add_argument("--s-grid", type=float, nargs="+")
    p.add_argument("--s-step", type=float, default=0.25)
    p.add_argument("--patches", type=int, nargs="+", default=[128, 114, 100, 89, 70])
    p.add_argument("--bins-list", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    p = sub.add_parser("plot")
    p.add_argument("--model", required=True)
    p.add_argument("--out")
    a = ap.parse_args()
    # per-command defaults (argparse parents share actions, so no set_defaults)
    if hasattr(a, "bins") and a.bins is None:
        a.bins = 2 if a.cmd == "modality" else 5
    if hasattr(a, "epochs") and a.epochs is None:
        a.epochs = 200 if a.cmd == "tune" else 1000
    {"run": cmd_run, "table2": cmd_table2, "modality": cmd_modality,
     "tune": cmd_tune, "plot": cmd_plot}[a.cmd](a)


if __name__ == "__main__":
    main()

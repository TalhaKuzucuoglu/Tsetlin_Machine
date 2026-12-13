# Human Activity Recognition with the Convolutional Tsetlin Machine (UCI-HAR)

A reproduction of Tarasyuk et al., *"Sensor-Modality-Aware Human Activity
Recognition with the Convolutional Tsetlin Machine"*, Sensors 2026, 26, 4482,
on the real UCI-HAR data and at the paper's scale.

## Files

| File | Contents |
|---|---|
| `ctm.py` | Small educational CTM (2D Noisy XOR) — first version |
| `ctm_timeseries.py` | Small-scale NumPy CTM on synthetic signals — first version |
| `ctm_fast.py` | **Fast CTM core** (numba, parallel on 16 cores, bit-packed literals) |
| `uci_har.py` | UCI-HAR raw-signal loader, subject-disjoint validation split, Booleanizer |
| `har_ctm.py` | Experiments: `run`, `table2`, `modality`, `tune`, `plot` |
| `har_plots.py` | The paper's Figures 3–7, confusion matrix, learning curve |
| `har_cair.py` | Runs the paper's own library (`pyTsetlinMachineParallel` 0.2.1) on UCI-HAR |
| `third_party/` | That library's PyPI source and the locally built `libTM.dll` (not in git) |
| `INPUT_PIPELINE.md` | How the input is Booleanized, patched and fed to the TM |
| `data/UCI HAR Dataset/` | Dataset (archive.ics.uci.edu) |
| `results/`, `models/`, `figures/` | Outputs (JSON, .npz models, PNG) |

## From small scale to large scale

| | `ctm_timeseries.py` | `har_ctm.py` (paper scale) |
|---|---|---|
| Data | synthetic, 5 classes, 4 channels × 64 | **UCI-HAR**, 6 classes, 9 channels × 128 |
| Samples | 400 train / 500 test | **7352 train / 2947 test** (subject-independent) |
| Clauses per class | 20 | **100** |
| T, s | 8, 3.75 | **9, 3.75** |
| Patch | 4 × 24 | **9 × 114** (15 positions) |
| Booleanization | 4 bins, quantile | **5 bins (4 thresholds), quantile + thermometer** |
| TA states | 200 | **256 (8 bits)** |
| Epochs | 25 | **1000** |
| Number of Tsetlin automata | ~38 K | **~4.9 M** |
| Speed | NumPy, single thread | numba, ~1 s/epoch |

The algorithm is the same as in the first versions (Type Ia / Ib / II feedback,
a random matching patch, one random negative class per sample). It mimics the
behaviour of `pyTsetlinMachineParallel`'s `MultiClassConvolutionalTsetlinMachine2D`,
which the paper uses: 256 states, all TAs start in the "weak exclude" state,
`boost_true_positive_feedback`, and patch positions added as thermometer bits
(these can be turned off with `--no-boost` and `--no-position`). With the same
settings, the old NumPy code and the new core reach the same accuracy on
synthetic data (5-seed averages of 95.8 % and 96.0 %).

## Usage

```powershell
# The paper's best configuration (Tables 3/4): 9x114 patch, 5 bins, 1000 epochs, 5 runs
python har_ctm.py run --patch 114 --bins 5 --epochs 1000 --runs 5 --save models/best_p114_b5.npz

# Table 2: patch {128,114} x bins {2,5}
python har_ctm.py table2 --epochs 1000 --runs 5

# Tables 5/6, Figure 7: 25 sensor/axis subsets (1 threshold, 9x114)
python har_ctm.py modality --epochs 1000

# Two-stage hyperparameter search on a subject-disjoint 80/20 validation split
python har_ctm.py tune --epochs 200

# Figures (written to figures/)
python har_ctm.py plot --model models/best_p114_b5.npz
```

Common options: `--clauses --T --s --patch --bins --method {auto,mean,median,quantile,quantile_paper,uniform,kmeans}
--encoding {thermometer,onehot} --layout {time,cair,circ9} --state-bits --epochs --runs --seed --eval-every`.
Use `run --channels total_acc_x total_acc_z ...` to pick a subset of channels.
`--layout cair` feeds our CTM the same patches the paper's library builds from a
(9 channels, 128 steps) input (see "The paper's library" below). `--layout circ9`
(use with `--patch 14`) is the control experiment for it: all channels, circular
shifts of 9 steps, no channel mixing.

### Running the paper's library

`pyTsetlinMachineParallel` is published only as C source that needs GCC with
OpenMP. On Windows it can be built with MinGW-w64 (e.g. `winget install
BrechtSanders.WinLibs.POSIX.UCRT`), from the PyPI 0.2.1 source unpacked in
`third_party/`:

```powershell
cd third_party\pyTsetlinMachineParallel-0.2.1
gcc -O3 -fopenmp -shared -static -I pyTsetlinMachineParallel pyTsetlinMachineParallel\ConvolutionalTsetlinMachine.c pyTsetlinMachineParallel\MultiClassConvolutionalTsetlinMachine.c pyTsetlinMachineParallel\Tools.c -o libTM.dll
cd ..\..
python har_cair.py --patch 114 --bins 5 --epochs 1000            # add --shuffle, --method quantile_paper
```

## Notes / differences from the paper

* With 1 threshold (2 bins) the threshold is the channel mean (the paper's
  baseline model). With more bins, the default (`auto` / `quantile`) uses the
  `b/bins` quantiles (5 bins → 20 %, 40 %, 60 %, 80 %). The paper instead defines
  θ_b = Q(b/B) with **B = the number of thresholds**, i.e. 25 %, 50 %, 75 % and
  100 % for 5 bins (its "four 25 % quantile thresholds"); this is available as
  `--method quantile_paper`. Its last threshold is the training maximum, so that
  bit is always 0 and only the three quartiles carry information.
* The reported test accuracy is the value at the last epoch; the test set is
  never used for model selection (`tune` uses only the validation split).
* The model size also counts the patch-position literals (the paper does not;
  the difference is < 0.4 %).
* Because of numba's parallel RNG, the same seed does not guarantee an
  identical result.

## Results (on this machine: 16 cores, numba)

**Main model** — 9×114 patch, 5 bins, C=100, T=9, s=3.75, **1000 epochs**, 1 run
(`results/p114_b5_C100_T9_s3.75_e1000_all.json`, `models/best_p114_b5.npz`):

| | This work | Paper (Table 2, 5-run mean) |
|---|---|---|
| Train accuracy | 98.08 % | 99.58 % |
| Test accuracy | **90.40 %** (90.3–91.9 across epochs); 5-run mean **91.15 ± 0.27 %** | 94.92 ± 0.31 % |
| WALKING / UP / DOWN | 92.3 / 83.0 / 97.4 % | 97.1 / 94.4 / 99.5 % |
| SITTING / STANDING / LAYING | 75.8 / 93.4 / 100 % | 88.2 / 90.9 / 100 % |
| Training time (1000 epochs) | 732 s | 1844 s (i7-12700H) |
| Inference | ~122 000 samples/s | 5 056 samples/s |
| Model size (training / deployment) | 4826 / 603 KB | 4809 / 601 KB |

**Table 2 — full paper protocol** (1000 epochs, **5 runs**, mean ± std —
`results/table2_e1000.json`, `results/logs/table2_e1000.log`, ~4 hours in total):

| | 9×128 / 2 bins | 9×128 / 5 bins | 9×114 / 2 bins | 9×114 / 5 bins |
|---|---|---|---|---|
| Train (this work) | 91.69 ± 0.30 | 98.23 ± 0.18 | 92.72 ± 0.16 | 98.41 ± 0.14 |
| **Test (this work)** | **83.75 ± 0.80** | **87.13 ± 1.16** | **87.16 ± 0.72** | **91.15 ± 0.27** |
| Test (paper) | 86.51 | 90.18 | 91.03 | 94.92 ± 0.31 |
| WALKING / UP / DOWN | 90.7 / 76.8 / 81.1 | 92.5 / 75.1 / 84.3 | 84.6 / 89.3 / 98.0 | 91.5 / 86.2 / 97.6 |
| SITTING / STANDING / LAYING | 57.2 / 93.6 / 100 | 79.1 / 89.5 / 100 | 55.9 / 95.0 / 100 | 78.4 / 93.0 / 100 |
| Training time (per run) | 512 s | 1104 s | 396 s | 747 s |
| Size training/deployment KB | 1350/169 | 5400/675 | 1219/152 | 4826/603 |

The paper's trends hold: the sliding patch (114) and the finer Booleanization
(5 bins) each raise accuracy by ~3.5–4 points, and together they give the best
result. SITTING benefits from the finer Booleanization (56 → 78 %), and the
stair classes benefit from the sliding patch (UP 75 → 86 %, DOWN 84 → 98 %).
Every configuration is 3–4 points behind the paper. (Single 200-epoch run:
`results/table2_e200.json`.)

**Modality analysis — full protocol** (Tables 5/6, 9×114, 1 threshold, 1000 epochs,
1 run — `results/modality_e1000.json`, `figures/modality.png`, ~1.7 hours):

| Rank | Subset | Channels | Test % | F1_w % |
|---|---|---|---|---|
| 1 | body_acc + total_acc + body_gyro (all) | 9 | **87.38** | 87.06 |
| 2 | body_acc + total_acc | 6 | 84.42 | 83.89 |
| 3 | body_gyro + total_acc | 6 | 82.35 | 81.98 |
| 4 | body_acc + body_gyro | 6 | 79.54 | 79.93 |
| 5 | total_acc_xy | 2 | 77.94 | 77.33 |
| 6 | total_acc_xz | 2 | 77.37 | 76.88 |
| 7 | total_acc_xyz | 3 | 74.86 | 74.53 |
| 10 | total_acc_x (best single channel) | 1 | 68.92 | 62.70 |
| 25 | total_acc_y | 1 | 31.96 | 25.64 |

* All 9 channels together are best, consistent with the 9×114 / 2-bin result in
  Table 2 (87.16 %).
* total_acc (the gravity component) is the most informative sensor: on its own
  it separates LAYING with ~98 % F1. The gyroscope and body_acc alone reach only
  ~50–75 % on LAYING.
* `total_acc_x` alone almost never recognizes SITTING (F1 0.81 %; 0.41 % in the
  paper). This shows that separating SITTING from STANDING needs more than one axis.
* In this run the best two-channel subset is `total_acc_xy` (77.94 %), followed
  closely by `total_acc_xz` (77.37 %), the paper's best. The gap is within
  single-run noise (the order was reversed at 200 epochs).
* All activity-wise F1 values (Table 6): `results/logs/modality_e1000.log`.

**Checks on the validation set (subject-disjoint 20 %)**, 150 epochs: turning
boost / position bits on or off makes only noise-level differences (86.6–91.5 %);
among T ∈ {9,15,25}, s ∈ {3.75, 6} the best is the paper's choice, **T=9, s=3.75**.

**The paper's quantile thresholds** (`--method quantile_paper`, 9×114, 5 bins,
C=100, T=9, s=3.75 — `results/p114_b5_C100_T9_s3.75_e1000_all_quantile_paper.json`,
`results/*_val.json`, logs in `results/logs/`):

| | Default Q(.20/.40/.60/.80) | Paper Q(.25/.50/.75/1.0) |
|---|---|---|
| Validation, 200 epochs, 2 runs | **90.52 ± 1.02** | 86.22 ± 0.48 |
| Test, 1000 epochs, 5 runs | **91.15 ± 0.27** | 90.15 ± 0.43 |
| Train, 1000 epochs, 5 runs | 98.41 ± 0.14 | 96.70 ± 0.30 |
| WALKING / UP / DOWN | 91.5 / 86.2 / 97.6 | 95.8 / 83.9 / 96.2 |
| SITTING / STANDING / LAYING | 78.4 / 93.0 / 100 | 77.7 / 87.3 / 100 |

The paper's definition is about 1 point worse on the test set and 4 points worse
on the validation split, with lower training accuracy: its last threshold (the
training maximum) never fires, so only three thresholds carry information. Using
the paper's exact thresholds therefore does **not** close the gap; it widens it.

**The paper's library** (`pyTsetlinMachineParallel` 0.2.1, built from its PyPI
source; 9×114, 5 bins, C=100, T=9, s=3.75, 1000 epochs — `har_cair.py`,
`results/cair_*.json`, `results/p114_b5_C100_T9_s3.75_e1000_all_cair.json`, logs in
`results/logs/`):

| | Test % | Train % | WALK / UP / DOWN | SIT / STAND / LAY |
|---|---|---|---|---|
| Our CTM, time layout (5 runs) | 91.15 ± 0.27 | 98.41 | 91.5 / 86.2 / 97.6 | 78.4 / 93.0 / 100 |
| Our CTM, `--layout cair` (5 runs) | 92.03 ± 0.25 | 98.33 | 92.3 / 89.2 / 99.5 | 77.0 / 94.2 / 100 |
| **Library** (5 runs) | **92.96 ± 0.43** (best epoch 93.64 ± 0.37) | 98.84 ± 0.36 | 91.2 / 92.6 / 99.6 | 80.0 / 94.6 / 100 |
| Library, shuffled every epoch (1 run) | 92.43 (best 93.89) | 98.59 | 87.5 / 94.1 / 99.8 | 78.4 / 95.1 / 100 |
| Library, `quantile_paper` (1 run) | 91.08 (best 92.23) | 97.21 | 95.6 / 92.4 / 99.1 | 68.6 / 91.2 / 100 |
| Paper (5 runs) | 94.92 ± 0.31 | 99.58 | 97.1 / 94.4 / 99.5 | 88.2 / 90.9 / 100 |

Reading the library's source turned up two differences from what the paper
describes and from our core:

1. **Input layout.** The Python wrapper flattens `X` of shape `(N, dim_x, dim_y, z)`,
   but the C code (`Tools.c`, `tm_encode`) reads it as `(dim_y, dim_x, z)`. For
   square images this is the same; for the paper's (9 channels × 128 steps) input
   with patch (9, 114) the library actually sees the 9 channel signals
   concatenated into one sequence of 1152 samples, re-cut into 128 rows of 9, and
   each patch covers 1026 consecutive samples of that sequence, sliding 9 samples
   at a time. `--layout cair` reproduces exactly these patches in our CTM (checked
   patch by patch) and gains ~0.9 points, mostly on the stair classes.
   Why does this layout help? See "Why the library's layout helps" below.
2. **Training.** The library trains on the examples in parallel (one thread per
   example, shared automata, per-clause locks) and does not shuffle them. Shuffling
   made no clear difference in one run.

With the library itself, test accuracy rises to 92.96 ± 0.43 % over 5 runs
(individual runs 92.40–93.72 %) and training accuracy to 98.8 %, close to the
paper's 99.6 %. Its speed also matches the paper's numbers once the hardware is
taken into account: 695 ± 5 s per 1000 epochs here (paper: 1844 s on an
i7-12700H laptop; our numba core: 747 s) and ~7 800 samples/s inference (paper:
5 056). The shuffled and `quantile_paper` rows are single runs; the paper's
literal threshold definition is worse with the library too.

**Why the library's layout helps.** It is *not* that a patch sees more of the
window: in both layouts a patch covers 1026 of the 1152 samples (89 %), and a
patch covering the whole window with no shifting (9×128) is much worse (87.13 %,
Table 2). The cair layout differs from the time layout in two other ways:

* **Shift range.** Its 15 positions move the content by 0, 9, …, 126 steps,
  almost the whole 128-step window, instead of 0–14 steps, so a clause can match a
  pattern wherever it occurs in the window.
* **Channel mixing.** A literal that slides past the end of one channel's signal
  lands on the next channel.

`--layout circ9 --patch 14` keeps the first and removes the second. Each row holds
9 consecutive time steps of all 9 channels; time wraps around circularly, so a
patch covers 126 steps of every channel, its 15 positions shift it by 0–126 steps,
and a literal always stays in its own channel. Test accuracy, as the mean of the
checkpoints at epochs 500–1000 (every 100) and as the final epoch
(`results/p14_b5_C100_T9_s3.75_e1000_all_circ9.json`):

| Layout | Shift range | Channel mixing | Epochs 500–1000 % | Final epoch % | WALK / UP / DOWN | SIT / STAND / LAY |
|---|---|---|---|---|---|---|
| time, 9×128 (whole window, 5 runs) | 0 | no | – | 87.13 ± 1.16 | | |
| time, 9×114 (5 runs) | 0–14 | no | 90.85 ± 0.14 | 91.15 ± 0.27 | 91.5 / 86.2 / 97.6 | 78.4 / 93.0 / 100 |
| circ9, 9×126 (3 runs) | 0–126 | no | 91.76 ± 0.37 | 91.52 ± 0.55 | 91.3 / 90.2 / 99.2 | 72.3 / 96.1 / 100 |
| cair, 1026 samples (5 runs) | 0–126 | yes | 92.30 ± 0.23 | 92.03 ± 0.25 | 92.3 / 89.2 / 99.5 | 77.0 / 94.2 / 100 |

The wide shift range accounts for roughly 0.9 of the 1.5-point gain (about two
thirds), with no channel mixing at all. It helps most on the walking classes,
which are periodic and whose phase within the window varies from example to
example; it does not help the static postures (SITTING is worse). The remaining
~0.5 points are not separated by this experiment: channel mixing, cair seeing
channels 1–7 in full, and the wrap-around seam in circ9 are all candidates, and
with only 3 circ9 runs the difference is within about one spread.

**Gap to the paper**: with our own core the gap is 3.8 points (91.15 vs 94.92 %);
with the paper's library and its settings it is **2.0 points** (92.96 vs 94.92 %,
5 runs each). Even the best epoch of each run (93.64 ± 0.37 %) stays 1.3 points
below the paper, so neither run-to-run spread nor reporting the best epoch closes
it. The input layout explains part of the original gap (see above) and the
quantile definition is ruled out. The rest is not explained by anything the
paper states; it may come from preprocessing, a different threshold or input
arrangement, or another detail the paper does not describe.

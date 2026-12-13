# How the input is prepared and fed to the Tsetlin Machine

In this project the raw sensor signals are converted into Boolean bits in five
steps before they reach the machine:

1. The raw UCI-HAR signals are read as they are.
2. Thresholds are computed per channel from the training data.
3. Each value is turned into bits with thermometer encoding.
4. The bits are cut into windows (patches) that slide along time, and position
   bits are added to each patch.
5. The result is packed into 64-bit words as literals (each bit and its negation).

Each step is explained below together with where it lives in the code. The
numbers are for the best configuration: 9 channels, 114-step patch, 5 bins.

```
raw signal (9 channels × 128 steps, floating point)
  → 4 thresholds per channel (from the training data only)
  → thermometer encoding: 4 bits per value
  → (128 time × 9 channels × 4 bits) Boolean tensor, time-major
  → 15 sliding patches (each 114 time steps × 9 channels) + 14 position bits
  → 4118 features + 4118 negations = 8236 literals
  → packed into 64-bit words: 15 × 65 uint64 per sample
```

---

## 1. Raw data — [uci_har.py:20](uci_har.py:20)

The dataset's 561 hand-crafted features are **not used**. Like the paper, we
read the raw signals in the `Inertial Signals` folder:

| Channel group | Contents |
|---|---|
| `body_acc_x/y/z` | Body acceleration with gravity removed |
| `body_gyro_x/y/z` | Gyroscope, angular velocity |
| `total_acc_x/y/z` | Total acceleration (including gravity, in g) |

- **Windows:** already provided by the dataset. Each window is 128 samples long
  (2.56 s at 50 Hz), and consecutive windows overlap by 50 %.
- **Shape in memory:** `X` is `(N, 9, 128)`, `float32`.
- **Labels:** shifted from 1–6 to 0–5.
- **Split:** the dataset's own split (7352 train, 2947 test). The people in the
  training and test sets are different, so the model is tested on people it has
  never seen.
- **Normalization:** none. Thresholds are computed separately for each channel,
  and quantile thresholds are unaffected by scaling, so no extra normalization
  is needed.

For the modality analysis only the requested channels are selected
([har_ctm.py:90](har_ctm.py:90)). The later steps work the same way; only `C`
gets smaller.

## 2. Computing the thresholds (`fit`) — [uci_har.py:84](uci_har.py:84)

A Tsetlin Machine can only see 0/1. So each floating-point value is turned into
questions of the form "is this value greater than this threshold?".

- Thresholds are computed **separately for each channel**. All time steps of all
  training windows of that channel are pooled together (7352 × 128 ≈ 941 k
  values per channel).
- **2 bins (1 threshold):** the threshold is the channel mean. This is the
  paper's base model.
- **5 bins (4 thresholds):** by default the thresholds are the 20 %, 40 %, 60 %
  and 80 % quantiles. Each bin holds about 20 % of the data, so each bit is
  roughly balanced. With equal-width bins, outliers would leave some bits almost
  never 1.
- **The paper's definition** (`--method quantile_paper`): θ_b = Q(b/B) for
  b = 1…B, where **B is the number of thresholds**. For 4 thresholds this gives
  the 25 %, 50 %, 75 % and 100 % quantiles, which is what the paper's example
  calls "four 25 % quantile thresholds". The 100 % quantile is the training
  maximum, so the 4th bit is always 0 (no test value exceeds it either): in
  effect the paper uses the three quartiles plus one constant bit. For
  `total_acc_x` the two definitions give:

  | Definition | Thresholds |
  |---|---|
  | Default, Q(.20/.40/.60/.80) | 0.472, 0.878, 0.993, 1.024 |
  | Paper, Q(.25/.50/.75/1.0) | 0.665, 0.956, 1.019, 2.198 |
- **The test data never enters the threshold computation.** The test set is
  encoded with the thresholds from training, so there is no data leakage.
- For comparison, `uniform` (equal width), `kmeans` and `median` are also
  available (the `--method` option).

## 3. Thermometer encoding (`transform`) — [uci_har.py:109](uci_har.py:109)

For each value, `bit_b = [x > θ_b]` is computed. With 4 thresholds every value
becomes 4 bits:

| Where the value falls | Bits (θ1 θ2 θ3 θ4) |
|---|---|
| x ≤ θ1 | 0 0 0 0 |
| θ1 < x ≤ θ2 | 1 0 0 0 |
| θ2 < x ≤ θ3 | 1 1 0 0 |
| θ3 < x ≤ θ4 | 1 1 1 0 |
| x > θ4 | 1 1 1 1 |

The advantage of thermometer encoding is that it preserves order. A clause can
say "x > θ2" with a single literal, and "x ≤ θ3" with the negation of a bit.
Their AND, `bit2 ∧ ¬bit3`, means "the value is between the 2nd and 3rd
threshold". So clauses can express intervals with two literals. With one-hot
encoding (`--encoding onehot`) a condition like "x is greater than this" cannot
be written as a single literal.

The output shape is `(N, W, C, B) = (N, 128, 9, 4)`. The axis order is chosen
deliberately to be **time-major**; the reason is in the next step.

## 4. Sliding patch and position bits (`encode`) — [ctm_fast.py:243](ctm_fast.py:243)

This is where the "convolution" in the Convolutional TM comes in.

**Patch:** each patch covers **all** 9 channels and 114 time steps. The patch
slides **only along time**, not across channels. There are
128 − 114 + 1 = **15 positions**.

**Why time-major:** when the tensor is flattened, the 9 channels × 4 bits = 36
bits of one time step sit next to each other. The bit index is
`(t·C + c)·B + b`. So the patch at position `p` is **one contiguous slice** of
the flattened array, from `p·36` to `p·36 + 4104`. Sliding the patch by one step
means shifting the slice by 36 bits.

**Position bits:** at first glance a convolution works on the principle of
"wherever the pattern appears in the window". Since position information may
also be useful, a 14-bit position code is appended to each patch. This code is
also thermometer-style: `pos_k = [p > k]`, k = 0…13.

```
p = 0  → 00000000000000
p = 3  → 11100000000000
p = 14 → 11111111111111
```

Using these bits and their negations, a clause can restrict itself to a range of
positions, such as "only the patches in the first half". If it does not need
that, it includes no position bits and stays position-independent. This matches
the behaviour of `pyTsetlinMachineParallel`, the library the paper uses.

Number of features per patch:

| Component | Bits |
|---|---|
| Patch bits (114 time × 9 channels × 4 bits) | 4104 |
| Position bits | 14 |
| **Number of features F** | **4118** |

## 5. Literals and bit packing — [ctm_fast.py:211](ctm_fast.py:211)

The TM uses every feature both as itself and as its negation: x₁…x₄₁₁₈ and
¬x₁…¬x₄₁₁₈, **8236 literals** in total. Each clause has one Tsetlin automaton
per literal. The automaton has 256 states (8 bits); if its state is 128 or more,
the literal is included in the clause.

For speed:
- Only the 4118 features are stored, packed into 64-bit `uint64` words (65
  words). That is `15 × 65` words per sample; the whole training set is about
  57 MB.
- The negations do not need to be stored separately. A clause is also kept as
  two masks: the included positive literals (`inc_pos`) and the included negated
  literals (`inc_neg`). Whether a patch satisfies a clause is found with a single
  operation per word:

  ```
  match  ⇔  (inc_pos & ~x) == 0   and   (inc_neg & x) == 0
  ```

  That is, none of the bits the clause requires is 0, and none of the bits whose
  negation it requires is 1. This needs roughly 64 times fewer operations than
  checking bit by bit.

## 6. How the machine uses this input

- **Inference:** if a clause is satisfied on **any** of the 15 patches, its
  output for that sample is 1 (OR over patches). For each class, 50 positive and
  50 negative clauses vote; the class with the highest sum is predicted.
- **Training:** if a clause is satisfied on more than one patch, one of them is
  chosen at random (reservoir sampling). Type Ia and Type II feedback use the
  bits of that patch. So the clause learns a sub-pattern that is "seen anywhere
  in the window".

## Input sizes by configuration

| Configuration | Positions | Bits / value | F (features) | Literals | Automata (6 × 100 × 2F) | Model size |
|---|---|---|---|---|---|---|
| 9×128, 2 bins | 1 | 1 | 1152 | 2304 | 1.38 M | 1350 KB |
| 9×128, 5 bins | 1 | 4 | 4608 | 9216 | 5.53 M | 5400 KB |
| 9×114, 2 bins | 15 | 1 | 1026 + 14 | 2080 | 1.25 M | 1219 KB |
| 9×114, 5 bins | 15 | 4 | 4104 + 14 | 8236 | 4.94 M | 4826 KB |

With 9×128 the patch covers the whole window, so there is a single position and
effectively no convolution. The ~4-point difference in Table 2 comes from this
temporal tolerance of the sliding patch. A walking step can be at the start or
the end of the window; the sliding patch can catch it either way.

## Open questions about the input

The gap to the paper was 3.8 points with our core and is 2.0 points with the
paper's own library (92.96 vs 94.92 %; see the README, "The paper's library").

1. **Quantile definition — resolved.** An earlier version of this document said
   the paper's "Q(b/B)" and "25 % quantiles" contradict each other. They do not:
   in the paper B is the number of thresholds, so Q(b/B) with B = 4 is exactly
   the 25/50/75/100 % quantiles. Our default (20/40/60/80 %) differs from the
   paper; the paper's version is available as `--method quantile_paper` (see the
   README for its results).
2. **Input layout — partly resolved.** The paper's library
   (`pyTsetlinMachineParallel` 0.2.1, `MultiClassConvolutionalTsetlinMachine2D`)
   does not slide its patch the way this document (and the paper's text)
   describes. Its Python wrapper flattens `X` of shape `(N, dim_x, dim_y, z)`, but
   its C code (`Tools.c`, `tm_encode`) reads the flat array as `(dim_y, dim_x, z)`:

   ```c
   image_pos = (y + p_y)*dim_x*dim_z + (x + p_x)*dim_z + z;
   ```

   With the paper's input `(N, 9, 128, B)` and patch `(9, 114)`, the library sees
   the 9 channel signals one after another as a single sequence of 1152 samples,
   cut into 128 rows of 9. Each patch covers 114 rows, i.e. 1026 consecutive
   samples of that sequence, and slides 9 samples at a time (15 positions, 14
   position bits, as before). Our CTM can be given exactly these patches with
   `har_ctm.py --layout cair`; this gains ~0.9 points over the time-major layout
   (92.03 vs 91.15 %, 5 runs each); the library itself reaches 92.96 ± 0.43 %. We do not know whether the paper used the
   library this way on purpose, but this is what its stated settings produce.

   The gain does not come from seeing more of the window (both layouts cover 89 %
   of the samples, and a 9×128 patch is worse). It comes mostly from the shift
   range: the 15 positions move the content by up to 126 steps instead of 14. The
   control layout `--layout circ9 --patch 14` (all channels, circular 9-step
   shifts, no channel mixing) recovers about two thirds of the gain; see "Why the
   library's layout helps" in the README.
3. **Preprocessing:** the paper does not say whether any additional processing
   was applied to the signals.

#!/usr/bin/env python3
"""
Fast multi-class Convolutional Tsetlin Machine for multichannel time series.

Same algorithm as ctm_timeseries.py (Type Ia / Ib / II feedback, random
matching patch, one random negative class per example), but compiled with
numba and parallelised across clauses, modelled after the
MultiClassConvolutionalTsetlinMachine2D of pyTsetlinMachineParallel, which the
paper uses:

  * 2^state_bits states per Tsetlin Automaton (8 bits -> 256 states, 1 byte
    each); include <=> state >= 2^(state_bits-1); every TA starts in the
    weakest exclude state.
  * Patch = all channels x `patch_len` time steps; it slides only along time.
    Optionally the patch position is appended as thermometer bits (like
    pyTsetlinMachineParallel does with the patch coordinates).
  * boost_true_positive_feedback: in Type Ia, true literals are always
    reinforced (otherwise with probability (s-1)/s).
  * A clause that includes no literal votes 1 during training (so it can
    learn), and 0 at prediction time.

Speed:
  * Input literals are bit-packed into uint64 words, and every clause keeps two
    packed include masks (positive / negated literals). A clause matches a
    patch iff  (inc_pos & ~x) == 0  and  (inc_neg & x) == 0  in every word.
  * Bernoulli(1/s) choices are drawn with geometric skips, so each clause
    update costs one pass over its literals plus ~2F/s random numbers.
  * Within one example, clause outputs and clause updates run in parallel
    (numba prange). This is exactly the sequential TM algorithm, because the
    class sum is computed before any clause is updated.
"""

import json

import numpy as np
from numba import njit, prange

ONE = np.uint64(1)


# ----------------------------------------------------------------------------
# numba kernels
# ----------------------------------------------------------------------------
@njit(inline="always")
def _skip(log1mq):
    """Number of failures before the next success of a Bernoulli(q) stream."""
    if log1mq == -np.inf:            # q == 1 -> every element is selected
        return 0
    u = np.random.random()
    return int(np.log(1.0 - u) / log1mq)


@njit(inline="always")
def _match(Xp, i, p, inc, m, j, nwords):
    for w in range(nwords):
        x = Xp[i, p, w]
        if (inc[m, j, 0, w] & ~x) != 0:
            return False
        if (inc[m, j, 1, w] & x) != 0:
            return False
    return True


@njit(inline="always")
def _lit(Xp, i, p, k, F):
    """Value (0/1) of literal k on patch p of example i (k >= F: negated)."""
    f = k if k < F else k - F
    bit = (Xp[i, p, f >> 6] >> np.uint64(f & 63)) & ONE
    return np.int64(bit) if k < F else 1 - np.int64(bit)


@njit(inline="always")
def _set_inc(inc, m, j, k, F, value):
    half = 0 if k < F else 1
    f = k if k < F else k - F
    mask = ONE << np.uint64(f & 63)
    if value:
        inc[m, j, half, f >> 6] |= mask
    else:
        inc[m, j, half, f >> 6] &= ~mask


@njit(cache=True)
def _clause_feedback(ta, inc, m, j, Xp, i, p, fired, type1, boost, F,
                     log1mq, mid, top):
    twoF = 2 * F
    if type1:
        if fired:                                         # ---- Type Ia
            nxt = _skip(log1mq)
            for k in range(twoF):
                sel = k == nxt
                if sel:
                    nxt = k + 1 + _skip(log1mq)
                if _lit(Xp, i, p, k, F) == 1:
                    # reinforce Include with prob. (s-1)/s (or always if boost)
                    if (boost or not sel) and ta[m, j, k] < top:
                        ta[m, j, k] += 1
                        if ta[m, j, k] == mid:
                            _set_inc(inc, m, j, k, F, True)
                elif sel and ta[m, j, k] > 0:              # reinforce Exclude, 1/s
                    if ta[m, j, k] == mid:
                        _set_inc(inc, m, j, k, F, False)
                    ta[m, j, k] -= 1
        else:                                             # ---- Type Ib
            k = _skip(log1mq)
            while k < twoF:
                if ta[m, j, k] > 0:
                    if ta[m, j, k] == mid:
                        _set_inc(inc, m, j, k, F, False)
                    ta[m, j, k] -= 1
                k += 1 + _skip(log1mq)
    elif fired:                                           # ---- Type II
        for k in range(twoF):
            if ta[m, j, k] < mid and _lit(Xp, i, p, k, F) == 0:
                ta[m, j, k] += 1
                if ta[m, j, k] == mid:
                    _set_inc(inc, m, j, k, F, True)


@njit(parallel=True, cache=True)
def _train_epoch(Xp, y, order, ta, inc, polarity, M, K, F, T, s, boost, mid, top):
    npos, nwords = Xp.shape[1], Xp.shape[2]
    K2 = 2 * K
    out = np.zeros(K2, np.uint8)
    chosen = np.zeros(K2, np.int64)
    upd = np.zeros(K2, np.int8)          # 0 none, 1 Type I, 2 Type II
    log1mq = np.log(1.0 - 1.0 / s) if s > 1.0 else -np.inf

    for idx in range(order.shape[0]):
        i = order[idx]
        target = y[i]
        neg = np.random.randint(0, M - 1)
        if neg >= target:
            neg += 1

        # 1) clause outputs for the target class and the sampled negative class
        for jj in prange(K2):
            m = target if jj < K else neg
            j = jj % K
            cnt = 0
            ch = -1
            for p in range(npos):
                if _match(Xp, i, p, inc, m, j, nwords):
                    cnt += 1
                    if np.random.random() * cnt < 1.0:      # reservoir sampling
                        ch = p
            out[jj] = 1 if cnt > 0 else 0
            chosen[jj] = ch

        # 2) clipped class sums and feedback probabilities
        v_t = 0
        v_n = 0
        for j in range(K):
            v_t += polarity[j] * out[j]
            v_n += polarity[j] * out[K + j]
        v_t = min(max(v_t, -T), T)
        v_n = min(max(v_n, -T), T)
        p_t = (T - v_t) / (2.0 * T)        # push target class sum up to +T
        p_n = (T + v_n) / (2.0 * T)        # push negative class sum down to -T
        for jj in range(K2):
            j = jj % K
            if jj < K:
                upd[jj] = 0 if np.random.random() >= p_t else (1 if polarity[j] > 0 else 2)
            else:
                upd[jj] = 0 if np.random.random() >= p_n else (1 if polarity[j] < 0 else 2)

        # 3) Tsetlin Automata updates, one clause per thread
        for jj in prange(K2):
            if upd[jj] != 0:
                m = target if jj < K else neg
                p = chosen[jj] if chosen[jj] >= 0 else 0
                _clause_feedback(ta, inc, m, jj % K, Xp, i, p, out[jj] == 1,
                                 upd[jj] == 1, boost, F, log1mq, mid, top)


@njit(parallel=True, cache=True)
def _class_sums(Xp, inc, nonempty, polarity, M, K):
    N, npos, nwords = Xp.shape
    sums = np.zeros((N, M), np.int32)
    for i in prange(N):
        for m in range(M):
            acc = 0
            for j in range(K):
                if nonempty[m, j]:
                    for p in range(npos):
                        if _match(Xp, i, p, inc, m, j, nwords):
                            acc += polarity[j]
                            break
            sums[i, m] = acc
    return sums


@njit(parallel=True, cache=True)
def _clause_outputs(Xp, inc, nonempty, M, K):
    N, npos, nwords = Xp.shape
    out = np.zeros((N, M, K), np.uint8)
    for i in prange(N):
        for m in range(M):
            for j in range(K):
                if nonempty[m, j]:
                    for p in range(npos):
                        if _match(Xp, i, p, inc, m, j, nwords):
                            out[i, m, j] = 1
                            break
    return out


# ----------------------------------------------------------------------------
# Python wrapper
# ----------------------------------------------------------------------------
def pack_bits(bits):
    """(..., F) array of 0/1 -> (..., ceil(F/64)) uint64, bit f in word f//64."""
    F = bits.shape[-1]
    nwords = (F + 63) // 64
    pad = nwords * 64 - F
    if pad:
        bits = np.concatenate(
            [bits, np.zeros(bits.shape[:-1] + (pad,), np.uint8)], axis=-1)
    packed = np.packbits(bits.astype(np.uint8), axis=-1, bitorder="little")
    return np.ascontiguousarray(packed).view(np.uint64)


class ConvTsetlinMachine1D:
    """Multi-class CTM whose patch covers all channels and slides along time.

    Input to `encode` is Boolean data of shape (N, W, C, B): W time steps,
    C channels, B bits per value (e.g. thermometer bits).
    """

    def __init__(self, n_classes, n_clauses=100, T=9, s=3.75, patch_len=114,
                 state_bits=8, boost=True, use_position=True, seed=None):
        assert n_clauses % 2 == 0, "need equal numbers of +/- clauses"
        assert 1 <= state_bits <= 8
        self.M, self.K, self.T, self.s = n_classes, n_clauses, int(T), float(s)
        self.patch_len, self.state_bits = patch_len, state_bits
        self.boost, self.use_position = bool(boost), bool(use_position)
        self.seed = seed
        self.polarity = np.array([1] * (n_clauses // 2) + [-1] * (n_clauses // 2),
                                 dtype=np.int32)
        self.ta = None

    # ---- input ---------------------------------------------------------------
    def encode(self, bits):
        """(N, W, C, B) 0/1 -> packed literals (N, n_positions, n_words)."""
        N, W, C, B = bits.shape
        P = min(self.patch_len, W)
        npos = W - P + 1
        self.W, self.C, self.B, self.npos = W, C, B, npos
        self.n_patch_feats = P * C * B
        self.n_pos_feats = (npos - 1) if self.use_position else 0
        self.F = self.n_patch_feats + self.n_pos_feats
        flat = bits.reshape(N, W * C * B)                 # time-major
        CB = C * B
        nwords = (self.F + 63) // 64
        Xp = np.empty((N, npos, nwords), np.uint64)
        for p in range(npos):
            feats = flat[:, p * CB:p * CB + self.n_patch_feats]
            if self.n_pos_feats:
                pos = (p > np.arange(npos - 1)).astype(np.uint8)
                feats = np.concatenate([feats, np.broadcast_to(pos, (N, npos - 1))], 1)
            Xp[:, p, :] = pack_bits(feats)
        return Xp

    # ---- training ------------------------------------------------------------
    def _init_state(self, nwords):
        self.mid = 1 << (self.state_bits - 1)
        self.top = (1 << self.state_bits) - 1
        self.ta = np.full((self.M, self.K, 2 * self.F), self.mid - 1, np.uint8)
        self.inc = np.zeros((self.M, self.K, 2, nwords), np.uint64)
        if self.seed is not None:
            _seed_numba(self.seed)
        self.rng = np.random.default_rng(self.seed)

    def fit_epoch(self, Xp, y):
        if self.ta is None:
            self._init_state(Xp.shape[2])
        order = self.rng.permutation(len(y)).astype(np.int64)
        _train_epoch(Xp, y.astype(np.int64), order, self.ta, self.inc,
                     self.polarity, self.M, self.K, self.F, self.T, self.s,
                     self.boost, self.mid, self.top)

    # ---- inference -------------------------------------------------------------
    def _nonempty(self):
        return self.inc.reshape(self.M, self.K, -1).any(axis=2)

    def class_sums(self, Xp):
        return _class_sums(Xp, self.inc, self._nonempty(), self.polarity, self.M, self.K)

    def predict(self, Xp):
        return self.class_sums(Xp).argmax(axis=1)

    def clause_outputs(self, Xp):
        return _clause_outputs(Xp, self.inc, self._nonempty(), self.M, self.K)

    # ---- inspection --------------------------------------------------------------
    def include_matrix(self):
        """Bool (M, K, 2F): literal k included in clause j of class m."""
        return self.ta >= self.mid

    def n_automata(self):
        return self.M * self.K * 2 * self.F

    def patch_literals(self):
        """Include masks restricted to the patch features, reshaped to
        (M, K, P, C, B) for positive and for negated literals."""
        inc = self.include_matrix()
        n = self.n_patch_feats
        shape = (self.M, self.K, n // (self.C * self.B), self.C, self.B)
        return (inc[:, :, :n].reshape(shape),
                inc[:, :, self.F:self.F + n].reshape(shape))

    # ---- persistence ---------------------------------------------------------------
    _ATTRS = ("M", "K", "T", "s", "patch_len", "state_bits", "boost", "use_position",
              "W", "C", "B", "npos", "n_patch_feats", "n_pos_feats", "F", "mid", "top")

    def save(self, path, **extra):
        meta = {a: getattr(self, a) for a in self._ATTRS}
        meta = {a: (v.item() if hasattr(v, "item") else v) for a, v in meta.items()}
        np.savez_compressed(path, ta=self.ta, inc=self.inc, polarity=self.polarity,
                            meta=np.array(json.dumps(meta)), **extra)

    @classmethod
    def load(cls, path):
        d = np.load(path, allow_pickle=False)
        meta = json.loads(str(d["meta"]))
        tm = cls(meta["M"], meta["K"], meta["T"], meta["s"], meta["patch_len"],
                 meta["state_bits"], meta["boost"], meta["use_position"])
        for a, v in meta.items():
            setattr(tm, a, v)
        tm.ta, tm.inc, tm.polarity = d["ta"], d["inc"], d["polarity"]
        extra = {k: d[k] for k in d.files if k not in ("ta", "inc", "polarity", "meta")}
        return tm, extra


@njit
def _seed_numba(seed):
    np.random.seed(seed)

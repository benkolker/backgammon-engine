"""Small fully connected network, Numba-compiled, with sparse-input forward pass.

Outputs (5, sigmoid), for the player on roll, before rolling:
    0 P(win)  1 P(win gammon or better)  2 P(win backgammon)
    3 P(lose gammon or worse)  4 P(lose backgammon)

Weights: W1 (NFEAT, H), b1 (H), W2 (NOUT, H), b2 (NOUT). Hidden activation is
sigmoid. W1 is stored input-major so a sparse input touches whole contiguous rows.
"""
import json
import os

import numpy as np
from numba import njit

from .encoding import NFEAT, encode_sparse

NOUT = 5


@njit(cache=True, fastmath=True)
def _sig(x):
    if x < -30.0:
        return 0.0
    if x > 30.0:
        return 1.0
    return 1.0 / (1.0 + np.exp(-x))


@njit(cache=True, fastmath=True)
def forward_sparse(W1, b1, W2, b2, idx, val, k, hid, out):
    H = b1.shape[0]
    for j in range(H):
        hid[j] = b1[j]
    for t in range(k):
        row = W1[idx[t]]
        v = val[t]
        for j in range(H):
            hid[j] += v * row[j]
    for j in range(H):
        hid[j] = _sig(hid[j])
    for o in range(NOUT):
        s = b2[o]
        w = W2[o]
        for j in range(H):
            s += w[j] * hid[j]
        out[o] = _sig(s)


@njit(cache=True, fastmath=True)
def add_row(acc, row, d):
    for j in range(acc.shape[0]):
        acc[j] += d * row[j]


@njit(cache=True, fastmath=True)
def output_layer(acc, W2, b2, hid, out):
    """Hidden activations and outputs from the first layer's weighted sum."""
    H = acc.shape[0]
    for j in range(H):
        hid[j] = _sig(acc[j])
    for o in range(NOUT):
        s = b2[o]
        w = W2[o]
        for j in range(H):
            s += w[j] * hid[j]
        out[o] = _sig(s)


@njit(cache=True)
def sanitize(p):
    """Enforce probability consistency: bg <= gammon <= win, etc."""
    w = min(max(p[0], 0.0), 1.0)
    wg = min(max(p[1], 0.0), w)
    wb = min(max(p[2], 0.0), wg)
    lg = min(max(p[3], 0.0), 1.0 - w)
    lb = min(max(p[4], 0.0), lg)
    p[0] = w; p[1] = wg; p[2] = wb; p[3] = lg; p[4] = lb


@njit(cache=True)
def invert(p, out):
    """Probabilities for the other player."""
    out[0] = 1.0 - p[0]
    out[1] = p[3]
    out[2] = p[4]
    out[3] = p[1]
    out[4] = p[2]


@njit(cache=True)
def equity(p):
    """Cubeless money equity (points per game at cube 1)."""
    return 2.0 * p[0] - 1.0 + p[1] - p[3] + p[2] - p[4]


@njit(cache=True)
def eval_positions(W1, b1, W2, b2, boards):
    """Evaluate many positions (player on roll). Returns (n,5) float64 sanitized."""
    n = boards.shape[0]
    H = b1.shape[0]
    res = np.empty((n, NOUT), dtype=np.float64)
    idx = np.empty(NFEAT, dtype=np.int64)
    val = np.empty(NFEAT, dtype=np.float32)
    hid = np.empty(H, dtype=np.float32)
    out = np.empty(NOUT, dtype=np.float32)
    p = np.empty(NOUT, dtype=np.float64)
    for i in range(n):
        k = encode_sparse(boards[i], idx, val)
        forward_sparse(W1, b1, W2, b2, idx, val, k, hid, out)
        for o in range(NOUT):
            p[o] = out[o]
        sanitize(p)
        res[i] = p
    return res


class Net:
    def __init__(self, hidden=128, seed=0, W1=None, b1=None, W2=None, b2=None, meta=None):
        rng = np.random.default_rng(seed)
        if W1 is None:
            W1 = (rng.standard_normal((NFEAT, hidden)) * (1.0 / np.sqrt(30))).astype(np.float32)
            b1 = np.zeros(hidden, dtype=np.float32)
            W2 = (rng.standard_normal((NOUT, hidden)) * (1.0 / np.sqrt(hidden))).astype(np.float32)
            b2 = np.zeros(NOUT, dtype=np.float32)
        self.W1, self.b1, self.W2, self.b2 = W1, b1, W2, b2
        self.meta = meta or {}

    @property
    def hidden(self):
        return self.b1.shape[0]

    def eval(self, boards):
        boards = np.ascontiguousarray(boards, dtype=np.int8)
        if boards.ndim == 1:
            return eval_positions(self.W1, self.b1, self.W2, self.b2, boards[None, :])[0]
        return eval_positions(self.W1, self.b1, self.W2, self.b2, boards)

    def copy(self):
        return Net(W1=self.W1.copy(), b1=self.b1.copy(), W2=self.W2.copy(), b2=self.b2.copy(),
                   meta=dict(self.meta))

    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".tmp.npz"
        np.savez(tmp, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2,
                 meta=np.array(json.dumps(self.meta)))
        os.replace(tmp, path)  # atomic: never leaves a half-written checkpoint

    @classmethod
    def load(cls, path):
        # close the file even on error: Windows cannot replace an open one (promotion restore)
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"])) if "meta" in z else {}
            return cls(W1=z["W1"].astype(np.float32), b1=z["b1"].astype(np.float32),
                       W2=z["W2"].astype(np.float32), b2=z["b2"].astype(np.float32), meta=meta)

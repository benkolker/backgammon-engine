"""Neural-network input encoding.

Always from the point of view of the player on roll. Layout (NFEAT = 200):

  0..95    my checkers, 4 units per point 1..24: n>=1, n>=2, n>=3, (n-3)/2
  96..191  opponent checkers, same scheme, on the same point indices
  192,193  my bar / 2, opponent bar / 2
  194,195  my borne off / 15, opponent borne off / 15
  196,197  my pip count / 167, opponent pip count / 167
  198      contact flag (1 if checkers can still interact)
  199      (opponent pips - my pips) / 40, clipped to [-2, 2]

The 196-unit base is the classic Tesauro-style truncated unary encoding
(also used, per its paper, by PureTD); the last 4 units are cheap race
features that a small network otherwise has to learn from scratch.

Inputs are sparse: only ~50 of 200 units are non-zero, which the network
code exploits (see nn.py).
"""
import numpy as np
from numba import njit

from .board import pip_counts, is_contact, checkers_on_board

NFEAT = 200


@njit(cache=True)
def encode_sparse(b, idx, val):
    """Write non-zero features into idx/val (length >= NFEAT). Returns count."""
    k = 0
    for i in range(1, 25):
        v = b[i]
        if v > 0:
            base = (i - 1) * 4
            n = v
        elif v < 0:
            base = 96 + (i - 1) * 4
            n = -v
        else:
            continue
        idx[k] = base; val[k] = 1.0; k += 1
        if n >= 2:
            idx[k] = base + 1; val[k] = 1.0; k += 1
        if n >= 3:
            idx[k] = base + 2; val[k] = 1.0; k += 1
        if n > 3:
            idx[k] = base + 3; val[k] = (n - 3) / 2.0; k += 1
    if b[25] > 0:
        idx[k] = 192; val[k] = b[25] / 2.0; k += 1
    if b[0] > 0:
        idx[k] = 193; val[k] = b[0] / 2.0; k += 1
    m, o = checkers_on_board(b)
    if m < 15:
        idx[k] = 194; val[k] = (15 - m) / 15.0; k += 1
    if o < 15:
        idx[k] = 195; val[k] = (15 - o) / 15.0; k += 1
    mp, op = pip_counts(b)
    idx[k] = 196; val[k] = mp / 167.0; k += 1
    idx[k] = 197; val[k] = op / 167.0; k += 1
    if is_contact(b):
        idx[k] = 198; val[k] = 1.0; k += 1
    d = (op - mp) / 40.0
    if d > 2.0:
        d = 2.0
    elif d < -2.0:
        d = -2.0
    if d != 0.0:
        idx[k] = 199; val[k] = d; k += 1
    return k


@njit(cache=True)
def encode_dense(b):
    x = np.zeros(NFEAT, dtype=np.float32)
    idx = np.empty(NFEAT, dtype=np.int64)
    val = np.empty(NFEAT, dtype=np.float32)
    k = encode_sparse(b, idx, val)
    for t in range(k):
        x[idx[t]] = val[t]
    return x

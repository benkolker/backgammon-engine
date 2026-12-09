"""Temporal-difference self-play training (Numba).

Each self-play move does a sampled-Bellman TD(0) update: the network's
estimate for the position before the roll is moved toward the value of the
position reached after the greedy (1-ply best) play for the actual roll, or
toward the true outcome when the game ends. This is TD(lambda=0) in Tesauro's
sense; the PureTD paper reports lambda=0 works best at scale.

`train_games` runs many games in parallel threads that share one set of
weights and update it without locks ("Hogwild!", Recht et al. 2011). Lock-free
updates make multi-threaded runs non-bit-reproducible; set threads=1 for exact
reproducibility.

Optional exact-bearoff targets: when both sides are in a contact-free
bearoff covered by the one-sided database, the target is the exact value
instead of the network bootstrap (see bearoff.py).
"""
import numpy as np
from numba import njit, prange, set_num_threads

from .board import flip, NPOS
from .encoding import NMAX, encode_n
from .movegen import legal_moves
from .nn import NOUT, forward_sparse, sanitize, invert, equity
from .rules import game_result, result_vector
from .movegen import ROLLS as _ROLLS


@njit(cache=True, fastmath=True)
def _update(W1, b1, W2, b2, idx, val, k, hid, out, target, alpha):
    H = b1.shape[0]
    dh = np.zeros(H, dtype=np.float32)
    for o in range(NOUT):
        d = alpha * (target[o] - out[o])  # cross-entropy gradient at sigmoid output
        w = W2[o]
        for j in range(H):
            dh[j] += d * w[j]
            w[j] += d * hid[j]
        b2[o] += d
    for j in range(H):
        dh[j] *= hid[j] * (1.0 - hid[j])
        b1[j] += dh[j]
    for t in range(k):
        row = W1[idx[t]]
        v = val[t]
        for j in range(H):
            row[j] += v * dh[j]


@njit(cache=True)
def _best_play(W1, b1, W2, b2, boards, idx, val, hid, out, pm, po):
    """Index of the best afterstate for the mover, and its outcome vector (mover's view)."""
    best = -1
    best_eq = -1e9
    best_p = np.zeros(NOUT, dtype=np.float64)
    for c in range(boards.shape[0]):
        r = game_result(boards[c])
        if r > 0:
            result_vector(r, pm)
        else:
            fb = flip(boards[c])
            k = encode_n(fb, idx, val, W1.shape[0])
            forward_sparse(W1, b1, W2, b2, idx, val, k, hid, out)
            for o in range(NOUT):
                po[o] = out[o]
            sanitize(po)
            invert(po, pm)
        e = equity(pm)
        if e > best_eq:
            best_eq = e
            best = c
            for o in range(NOUT):
                best_p[o] = pm[o]
    return best, best_p


@njit(cache=True)
def _play_train_game(W1, b1, W2, b2, alpha, start, learn):
    H = b1.shape[0]
    idx = np.empty(NMAX, dtype=np.int64)
    val = np.empty(NMAX, dtype=np.float32)
    hid = np.empty(H, dtype=np.float32)
    out = np.empty(NOUT, dtype=np.float32)
    hid2 = np.empty(H, dtype=np.float32)
    out2 = np.empty(NOUT, dtype=np.float32)
    pm = np.empty(NOUT, dtype=np.float64)
    po = np.empty(NOUT, dtype=np.float64)
    target = np.empty(NOUT, dtype=np.float32)
    b = start.copy()
    nmoves = 0
    result = 0
    while True:
        d1 = np.random.randint(1, 7)
        d2 = np.random.randint(1, 7)
        boards, _ = legal_moves(b, d1, d2)
        best, bp = _best_play(W1, b1, W2, b2, boards, idx, val, hid2, out2, pm, po)
        if learn:
            k = encode_n(b, idx, val, W1.shape[0])
            forward_sparse(W1, b1, W2, b2, idx, val, k, hid, out)
            for o in range(NOUT):
                target[o] = bp[o]
            _update(W1, b1, W2, b2, idx, val, k, hid, out, target, alpha)
        nmoves += 1
        r = game_result(boards[best])
        if r > 0:
            result = r if nmoves % 2 == 1 else -r  # from the first mover's view
            break
        b = flip(boards[best])
        if nmoves > 2000:
            break
    return nmoves, result


@njit(cache=True)
def _play_train_game_exact(W1, b1, W2, b2, alpha, start):
    """Exact-Bellman variant: the target for the position before the roll is
    the average over all 21 rolls of the best play's value (a 1-ply backup),
    instead of the value after the one roll actually thrown. ~21x the cost."""
    from_rolls = _ROLLS
    H = b1.shape[0]
    idx = np.empty(NMAX, dtype=np.int64)
    val = np.empty(NMAX, dtype=np.float32)
    hid = np.empty(H, dtype=np.float32)
    out = np.empty(NOUT, dtype=np.float32)
    hid2 = np.empty(H, dtype=np.float32)
    out2 = np.empty(NOUT, dtype=np.float32)
    pm = np.empty(NOUT, dtype=np.float64)
    po = np.empty(NOUT, dtype=np.float64)
    target = np.empty(NOUT, dtype=np.float32)
    acc = np.empty(NOUT, dtype=np.float64)
    b = start.copy()
    nmoves = 0
    while True:
        acc[:] = 0.0
        for r in range(21):
            d1 = from_rolls[r, 0]
            d2 = from_rolls[r, 1]
            w = 1.0 / 36.0 if d1 == d2 else 2.0 / 36.0
            boards, _ = legal_moves(b, d1, d2)
            _, bp = _best_play(W1, b1, W2, b2, boards, idx, val, hid2, out2, pm, po)
            for o in range(NOUT):
                acc[o] += w * bp[o]
        k = encode_n(b, idx, val, W1.shape[0])
        forward_sparse(W1, b1, W2, b2, idx, val, k, hid, out)
        for o in range(NOUT):
            target[o] = acc[o]
        _update(W1, b1, W2, b2, idx, val, k, hid, out, target, alpha)
        d1 = np.random.randint(1, 7)
        d2 = np.random.randint(1, 7)
        boards, _ = legal_moves(b, d1, d2)
        best, _ = _best_play(W1, b1, W2, b2, boards, idx, val, hid2, out2, pm, po)
        nmoves += 1
        if game_result(boards[best]) > 0 or nmoves > 2000:
            break
        b = flip(boards[best])
    return nmoves


@njit(cache=True, parallel=True)
def _train_parallel(W1, b1, W2, b2, alpha, ngames, starts, seeds, exact):
    moves = np.zeros(ngames, dtype=np.int64)
    for g in prange(ngames):
        np.random.seed(seeds[g])
        if exact:
            moves[g] = _play_train_game_exact(W1, b1, W2, b2, alpha, starts[g % starts.shape[0]])
        else:
            m, _ = _play_train_game(W1, b1, W2, b2, alpha, starts[g % starts.shape[0]], True)
            moves[g] = m
    return moves


def train_games(net, ngames, alpha, seed, threads=None, start=None, exact=False):
    """Run ngames self-play TD games, updating net in place. Returns total moves.
    exact=True uses exact-Bellman (all 21 rolls) targets."""
    from .board import start_position
    if threads:
        set_num_threads(threads)
    if start is None:
        start = start_position()
    starts = np.ascontiguousarray(start, dtype=np.int8).reshape(-1, NPOS)   # one position, or one per game (cycled)
    rng = np.random.default_rng(seed)
    seeds = rng.integers(0, 2**31 - 1, size=ngames)
    moves = _train_parallel(net.W1, net.b1, net.W2, net.b2, np.float32(alpha), ngames,
                            starts, seeds, bool(exact))
    return int(moves.sum())

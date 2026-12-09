"""Evaluation with lookahead (expectiminimax over dice), and rollouts. Numba core.

Ply naming follows GNU Backgammon: "0-ply" is the static evaluation of the
position reached by a play; "1-ply" looks one roll ahead (averages the
opponent's 21 rolls, each answered by their best 0-ply play); "2-ply" looks
two rolls ahead. Deeper nodes are pruned to the K best plays by 0-ply
equity (move filter) to keep 2-ply affordable on a laptop CPU.

`ctx` is a tuple (W1, b1, W2, b2, keys1, dist, gdist, keys2, V, use_bearoff,
R1, Rb1, R2, Rb2) so the networks and bearoff tables travel together; R* is the race
network (1-element dummies when there is none).
"""
import numpy as np
from numba import njit, prange

from .board import flip
from .bearoff import is_bearoff, bearoff_probs
from .encoding import NFEAT, NMAX, encode_n
from .movegen import legal_moves, ROLLS, ROLL_PROBS
from .board import is_contact
from .nn import NOUT, add_row, output_layer, forward_routed, forward_sparse, sanitize, invert, equity
from .rules import game_result, result_vector


@njit(cache=True)
def onroll0(ctx, b, out):
    W1, b1, W2, b2, keys1, dist, gdist, keys2, V, use_bo, R1, Rb1, R2, Rb2 = ctx
    if use_bo and is_bearoff(b):
        bearoff_probs(b, keys1, dist, gdist, keys2, V, out)
        return
    idx = np.empty(NMAX, dtype=np.int64)
    val = np.empty(NMAX, dtype=np.float32)
    hid = np.empty(max(b1.shape[0], Rb1.shape[0]), dtype=np.float32)
    o = np.empty(NOUT, dtype=np.float32)
    forward_routed(W1, b1, W2, b2, R1, Rb1, R2, Rb2, b, idx, val, hid, o)
    for t in range(NOUT):
        out[t] = o[t]
    sanitize(out)


@njit(cache=True)
def after0(ctx, a, out):
    r = game_result(a)
    if r > 0:
        result_vector(r, out)
        return
    tmp = np.empty(NOUT, dtype=np.float64)
    onroll0(ctx, flip(a), tmp)
    invert(tmp, out)


@njit(cache=True)
def _best_after0(ctx, boards, out):
    """Best play by static equity. Sibling positions differ in a few features
    only, so the first layer's weighted sum is updated by those differences
    instead of being rebuilt (same values up to float32 rounding)."""
    W1, b1, W2, b2, keys1, dist, gdist, keys2, V, use_bo, R1, Rb1, R2, Rb2 = ctx
    H = b1.shape[0]
    use_race = Rb1.shape[0] > 1
    idx = np.empty(NMAX, dtype=np.int64)
    val = np.empty(NMAX, dtype=np.float32)
    x = np.zeros(NMAX, dtype=np.float32)    # features currently in acc
    y = np.zeros(NMAX, dtype=np.float32)
    acc = b1.copy()
    hid = np.empty(max(H, Rb1.shape[0]), dtype=np.float32)
    o = np.empty(NOUT, dtype=np.float32)
    q = np.empty(NOUT, dtype=np.float64)
    p = np.empty(NOUT, dtype=np.float64)
    best_e = -1e9
    bi = 0
    for c in range(boards.shape[0]):
        a = boards[c]
        r = game_result(a)
        if r > 0:
            result_vector(r, p)
        else:
            f = flip(a)
            if use_bo and is_bearoff(f):
                bearoff_probs(f, keys1, dist, gdist, keys2, V, q)
            elif use_race and not is_contact(f):
                k = encode_n(f, idx, val, R1.shape[0])
                forward_sparse(R1, Rb1, R2, Rb2, idx, val, k, hid, o)
                for t in range(NOUT):
                    q[t] = o[t]
                sanitize(q)
            else:
                k = encode_n(f, idx, val, W1.shape[0])
                y[:] = 0.0
                for t in range(k):
                    y[idx[t]] = val[t]
                for i in range(W1.shape[0]):
                    d = y[i] - x[i]
                    if d != 0.0:
                        add_row(acc, W1[i], d)
                        x[i] = y[i]
                output_layer(acc, W2, b2, hid, o)
                for t in range(NOUT):
                    q[t] = o[t]
                sanitize(q)
            invert(q, p)
        e = equity(p)
        if e > best_e:
            best_e = e
            bi = c
            out[:] = p
    return bi

@njit(cache=True)
def onroll1(ctx, b, out):
    out[:] = 0.0
    p = np.empty(NOUT, dtype=np.float64)
    for r in range(ROLLS.shape[0]):
        boards, _ = legal_moves(b, ROLLS[r, 0], ROLLS[r, 1])
        _best_after0(ctx, boards, p)
        for t in range(NOUT):
            out[t] += ROLL_PROBS[r] * p[t]


@njit(cache=True)
def after1(ctx, a, out):
    r = game_result(a)
    if r > 0:
        result_vector(r, out)
        return
    tmp = np.empty(NOUT, dtype=np.float64)
    onroll1(ctx, flip(a), tmp)
    invert(tmp, out)


@njit(cache=True)
def _topk(eqs, k, margin):
    order = np.argsort(-eqs)
    n = min(k, order.shape[0])
    m = 1
    while m < n and eqs[order[m]] >= eqs[order[0]] - margin:
        m += 1
    return order[:m]


@njit(cache=True)
def onroll2(ctx, b, out, k):
    out[:] = 0.0
    p = np.empty(NOUT, dtype=np.float64)
    q = np.empty(NOUT, dtype=np.float64)
    for r in range(ROLLS.shape[0]):
        boards, _ = legal_moves(b, ROLLS[r, 0], ROLLS[r, 1])
        n = boards.shape[0]
        eqs = np.empty(n)
        for c in range(n):
            after0(ctx, boards[c], p)
            eqs[c] = equity(p)
        cand = _topk(eqs, k, 0.10)
        best_e = -1e9
        for c in cand:
            after1(ctx, boards[c], p)
            e = equity(p)
            if e > best_e:
                best_e = e
                q[:] = p
        for t in range(NOUT):
            out[t] += ROLL_PROBS[r] * q[t]


@njit(cache=True)
def after_ply(ctx, a, ply, k, out):
    if ply <= 0:
        after0(ctx, a, out)
    elif ply == 1:
        after1(ctx, a, out)
    else:
        r = game_result(a)
        if r > 0:
            result_vector(r, out)
            return
        tmp = np.empty(NOUT, dtype=np.float64)
        onroll2(ctx, flip(a), tmp, k)
        invert(tmp, out)


@njit(cache=True)
def onroll_ply(ctx, b, ply, k, out):
    if ply <= 0:
        onroll0(ctx, b, out)
    elif ply == 1:
        onroll1(ctx, b, out)
    else:
        onroll2(ctx, b, out, k)


@njit(cache=True, parallel=True)
def eval_afters(ctx, boards, ply, k):
    """Probabilities (mover's view) for many afterstates, in parallel."""
    n = boards.shape[0]
    res = np.empty((n, NOUT), dtype=np.float64)
    for i in prange(n):
        p = np.empty(NOUT, dtype=np.float64)
        after_ply(ctx, boards[i], ply, k, p)
        res[i] = p
    return res


# ------------------------------------------------------------------ rollouts

@njit(cache=True)
def _rollout_one(ctx, a, first_roll, truncate, seed):
    """One cubeless rollout trial from afterstate a (mover's view).
    Both sides play 0-ply greedy. If truncate>0, stop after that many plies and
    use the static evaluation. Returns outcome vector for the original mover."""
    np.random.seed(seed)
    out = np.empty(NOUT, dtype=np.float64)
    r = game_result(a)
    if r > 0:
        result_vector(r, out)
        return out
    b = flip(a)
    mover_is_root = False  # side on roll in b is the root's opponent
    p = np.empty(NOUT, dtype=np.float64)
    ply = 0
    while True:
        if ply == 0:
            d1 = first_roll // 6 + 1
            d2 = first_roll % 6 + 1
        else:
            d1 = np.random.randint(1, 7)
            d2 = np.random.randint(1, 7)
        boards, _ = legal_moves(b, d1, d2)
        bi = _best_after0(ctx, boards, p)
        ply += 1
        rr = game_result(boards[bi])
        if rr > 0:
            result_vector(rr, out)
            if not mover_is_root:
                tmp = out.copy()
                invert(tmp, out)
            return out
        b = flip(boards[bi])
        mover_is_root = not mover_is_root
        if truncate > 0 and ply >= truncate:
            # b is from the view of the side on roll; mover_is_root says whose turn just ended
            onroll0(ctx, b, p)
            # side on roll in b is root iff the previous mover was not root
            if mover_is_root:
                # previous mover was the opponent; root is on roll now
                out[:] = p
            else:
                invert(p, out)
            return out


@njit(cache=True, parallel=True)
def rollout(ctx, a, ntrials, truncate, seed):
    """Mean and standard error of outcome probabilities over ntrials (first roll
    stratified over the 36 dice combinations)."""
    res = np.empty((ntrials, NOUT), dtype=np.float64)
    for t in prange(ntrials):
        res[t] = _rollout_one(ctx, a, t % 36, truncate, seed + t * 7919)
    mean = np.empty(NOUT)
    se = np.empty(NOUT)
    eq = np.empty(ntrials)
    for t in range(ntrials):
        eq[t] = equity(res[t])
    for o in range(NOUT):
        mean[o] = res[:, o].mean()
        se[o] = res[:, o].std() / np.sqrt(ntrials)
    return mean, se, eq.mean(), eq.std() / np.sqrt(ntrials)

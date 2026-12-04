"""Complete legal move generation (Numba-compiled).

`legal_moves(b, d1, d2)` returns every distinct legal *play* for the roll, as
resulting positions (still from the mover's point of view, not flipped) plus one
checker-move sequence that produces each.

Rules implemented:
  * doubles are played four times;
  * a player must use as many dice as possible;
  * if only one die of a non-double can be used, the higher one must be used
    when either could be;
  * checkers on the bar must enter before anything else moves;
  * a point held by two or more opposing checkers is blocked;
  * landing on a single opposing checker hits it (it goes to the opponent's bar);
  * bearing off only with all 15 checkers in the home board (or already off);
    a die larger than needed may bear off from the highest occupied point only.

Plays are distinct by resulting position: two sequences that reach the same
position are the same play.
"""
import numpy as np
from numba import njit

NPOS = 26
MAXDICE = 4


@njit(cache=True, inline="always")
def _all_home(b):
    if b[25] > 0:
        return False
    for i in range(7, 25):
        if b[i] > 0:
            return False
    return True


@njit(cache=True)
def _dest(b, src, d):
    """Destination of moving a checker from src with die d, or -99 if illegal.
    Destination 0 means bearing off."""
    if b[25] > 0:
        if src != 25:
            return -99
        dest = 25 - d
        if b[dest] <= -2:
            return -99
        return dest
    if src == 25 or b[src] <= 0:
        return -99
    dest = src - d
    if dest >= 1:
        if b[dest] <= -2:
            return -99
        return dest
    # bearing off
    if not _all_home(b):
        return -99
    if dest == 0:
        return 0
    # oversized die: only from the highest occupied point
    for i in range(src + 1, 7):
        if b[i] > 0:
            return -99
    return 0


@njit(cache=True, inline="always")
def _apply(b, src, dest, out):
    for i in range(NPOS):
        out[i] = b[i]
    out[src] -= 1
    if dest >= 1:
        if out[dest] == -1:
            out[dest] = 0
            out[0] += 1
        out[dest] += 1


@njit(cache=True, inline="always")
def _hash(b):
    h = np.uint64(1469598103934665603)
    for i in range(NPOS):
        h ^= np.uint64(np.int64(b[i]) + 16)
        h *= np.uint64(1099511628211)
    return np.int64(h)


@njit(cache=True)
def _same(a, i, j):
    for k in range(NPOS):
        if a[i, k] != a[j, k]:
            return False
    return True


@njit(cache=True)
def _dedup(boards, n):
    """Indices of distinct boards among boards[:n]."""
    if n == 0:
        return np.empty(0, dtype=np.int64)
    hs = np.empty(n, dtype=np.int64)
    for i in range(n):
        hs[i] = _hash(boards[i])
    order = np.argsort(hs, kind="mergesort")
    keep = np.empty(n, dtype=np.int64)
    nk = 0
    run_start = 0  # index into keep where the current equal-hash run begins
    for t in range(n):
        i = order[t]
        if t == 0 or hs[i] != hs[order[t - 1]]:
            run_start = nk
            keep[nk] = i
            nk += 1
        else:
            dup = False
            for r in range(run_start, nk):
                if _same(boards, i, keep[r]):
                    dup = True
                    break
            if not dup:
                keep[nk] = i
                nk += 1
    return keep[:nk]


@njit(cache=True)
def _expand(b0, dice, nd, res_b, res_m, res_used, res_first, nres):
    """Breadth-first expansion of one dice order. Appends terminal plays."""
    cap = 64
    cur_b = np.empty((cap, NPOS), dtype=np.int8)
    cur_m = np.full((cap, MAXDICE, 2), -1, dtype=np.int8)
    cur_b[0, :] = b0
    ncur = 1
    for level in range(nd):
        d = dice[level]
        nxt_cap = max(64, ncur * 16)
        nxt_b = np.empty((nxt_cap, NPOS), dtype=np.int8)
        nxt_m = np.full((nxt_cap, MAXDICE, 2), -1, dtype=np.int8)
        nnxt = 0
        for c in range(ncur):
            moved = False
            b = cur_b[c]
            for src in range(25, 0, -1):
                dest = _dest(b, src, d)
                if dest == -99:
                    continue
                moved = True
                if nnxt >= nxt_cap:
                    nb2 = np.empty((nxt_cap * 2, NPOS), dtype=np.int8)
                    nm2 = np.full((nxt_cap * 2, MAXDICE, 2), -1, dtype=np.int8)
                    nb2[:nxt_cap] = nxt_b
                    nm2[:nxt_cap] = nxt_m
                    nxt_b = nb2
                    nxt_m = nm2
                    nxt_cap *= 2
                _apply(b, src, dest, nxt_b[nnxt])
                nxt_m[nnxt] = cur_m[c]
                nxt_m[nnxt, level, 0] = src
                nxt_m[nnxt, level, 1] = dest
                nnxt += 1
                if b[25] > 0:
                    break  # only bar entry is possible, one source
            if not moved:
                # terminal with `level` dice used
                if nres[0] >= res_b.shape[0]:
                    return False
                k = nres[0]
                res_b[k] = b
                res_m[k] = cur_m[c]
                res_used[k] = level
                res_first[k] = dice[0]
                nres[0] += 1
        if nnxt == 0:
            return True
        keep = _dedup(nxt_b, nnxt)
        ncur = keep.shape[0]
        cur_b = np.empty((ncur, NPOS), dtype=np.int8)
        cur_m = np.empty((ncur, MAXDICE, 2), dtype=np.int8)
        for t in range(ncur):
            cur_b[t] = nxt_b[keep[t]]
            cur_m[t] = nxt_m[keep[t]]
    for c in range(ncur):
        if nres[0] >= res_b.shape[0]:
            return False
        k = nres[0]
        res_b[k] = cur_b[c]
        res_m[k] = cur_m[c]
        res_used[k] = nd
        res_first[k] = dice[0]
        nres[0] += 1
    return True


@njit(cache=True)
def legal_moves(b, d1, d2):
    """All distinct legal plays.

    Returns (boards[n,26] int8, moves[n,4,2] int8). moves rows are (from, to);
    from 25 = bar, to 0 = borne off, unused rows are -1. If no checker can be
    moved, returns one play: the unchanged position with no moves.
    """
    cap = 4096
    while True:
        res_b = np.empty((cap, NPOS), dtype=np.int8)
        res_m = np.empty((cap, MAXDICE, 2), dtype=np.int8)
        res_used = np.empty(cap, dtype=np.int64)
        res_first = np.empty(cap, dtype=np.int64)
        nres = np.zeros(1, dtype=np.int64)
        ok = True
        if d1 == d2:
            dice = np.array([d1, d1, d1, d1], dtype=np.int64)
            ok = _expand(b, dice, 4, res_b, res_m, res_used, res_first, nres)
        else:
            dice = np.array([d1, d2, 0, 0], dtype=np.int64)
            ok = _expand(b, dice, 2, res_b, res_m, res_used, res_first, nres)
            if ok:
                dice2 = np.array([d2, d1, 0, 0], dtype=np.int64)
                ok = _expand(b, dice2, 2, res_b, res_m, res_used, res_first, nres)
        if ok:
            break
        cap *= 4
    n = nres[0]
    maxused = 0
    for i in range(n):
        if res_used[i] > maxused:
            maxused = res_used[i]
    hi = max(d1, d2)
    need_hi = False
    if maxused == 1 and d1 != d2:
        for i in range(n):
            if res_used[i] == 1 and res_first[i] == hi:
                need_hi = True
                break
    sel = np.empty(n, dtype=np.int64)
    ns = 0
    for i in range(n):
        if res_used[i] != maxused:
            continue
        if need_hi and res_first[i] != hi:
            continue
        sel[ns] = i
        ns += 1
    fb = np.empty((ns, NPOS), dtype=np.int8)
    fm = np.empty((ns, MAXDICE, 2), dtype=np.int8)
    for t in range(ns):
        fb[t] = res_b[sel[t]]
        fm[t] = res_m[sel[t]]
    keep = _dedup(fb, ns)
    ob = np.empty((keep.shape[0], NPOS), dtype=np.int8)
    om = np.empty((keep.shape[0], MAXDICE, 2), dtype=np.int8)
    for t in range(keep.shape[0]):
        ob[t] = fb[keep[t]]
        om[t] = fm[keep[t]]
    return ob, om


# 21 distinct rolls with probabilities (doubles 1/36, others 2/36)
ROLLS = np.array([(i, j) for i in range(1, 7) for j in range(i, 7)], dtype=np.int64)
ROLL_PROBS = np.array([1.0 / 36 if i == j else 2.0 / 36 for i, j in ROLLS], dtype=np.float64)


def move_to_str(mv, d1=None, d2=None):
    """Format a move sequence like '24/18 13/11*' is not tracked (hits shown via board diff);
    here: '24/18 13/11', 'bar/22', '6/off'."""
    parts = []
    for k in range(mv.shape[0]):
        s, t = int(mv[k, 0]), int(mv[k, 1])
        if s < 0:
            break
        a = "bar" if s == 25 else str(s)
        z = "off" if t == 0 else str(t)
        parts.append(f"{a}/{z}")
    return " ".join(parts) if parts else "(no move)"

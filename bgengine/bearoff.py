"""Bearoff databases, built from scratch by dynamic programming.

One-sided database (all positions of 0..15 checkers on points 1..6, 54,264
positions): for each position, the probability distribution of the number of
rolls needed to bear off every checker, playing each roll to minimise the
expected number of rolls; and, for 15-checker positions, the distribution of
rolls until the *first* checker is off (used for gammon chances).

Combining two one-sided distributions gives race win and gammon chances. This
is the standard one-sided approximation (it is not exact for win probability
because minimising mean rolls is not always the same as maximising wins).

Two-sided database (both players with at most 6 checkers left, all in their
home boards, 924 x 924 positions): exact cubeless probability that the player
on roll wins, by full expectimax over all 21 rolls and every legal play.
No gammons are possible there.

Build with: python tools/build_bearoff.py   (writes data/bearoff.npz)
"""
import os

import numpy as np
from numba import njit

from .movegen import legal_moves, ROLLS, ROLL_PROBS

MAXR = 40  # distribution length (rolls 0..MAXR-1)
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "bearoff.npz")


def enumerate_positions(maxc):
    out = []
    def rec(prefix, left):
        if len(prefix) == 6:
            out.append(tuple(prefix))
            return
        for c in range(left + 1):
            rec(prefix + [c], left - c)
    rec([], maxc)
    arr = np.array(out, dtype=np.int64)
    return arr


@njit(cache=True)
def key_of(c):
    k = 0
    for i in range(6):
        k = k * 16 + c[i]
    return k


@njit(cache=True)
def key_of_board(b, mine):
    """Key of one side's home-board checkers. mine=True: points 1..6 of b;
    mine=False: opponent checkers, their point i is my 25-i."""
    k = 0
    for i in range(6):
        if mine:
            v = b[i + 1]
        else:
            v = -b[24 - i]
        if v < 0:
            v = 0
        k = k * 16 + v
    return k


@njit(cache=True)
def lookup(keys, k):
    i = np.searchsorted(keys, k)
    if i < keys.shape[0] and keys[i] == k:
        return i
    return -1


@njit(cache=True)
def _succ(pos, d1, d2):
    b = np.zeros(26, dtype=np.int8)
    for i in range(6):
        b[i + 1] = pos[i]
    boards, _ = legal_moves(b, d1, d2)
    return boards


@njit(cache=True)
def build_one_sided(pos, keys, order, rolls, probs):
    n = pos.shape[0]
    dist = np.zeros((n, MAXR), dtype=np.float64)
    gdist = np.zeros((n, MAXR), dtype=np.float64)
    tot = np.zeros(n, dtype=np.int64)
    for i in range(n):
        tot[i] = pos[i].sum()
    for oi in range(n):
        i = order[oi]
        if tot[i] == 0:
            dist[i, 0] = 1.0
            continue
        for r in range(rolls.shape[0]):
            boards = _succ(pos[i], rolls[r, 0], rolls[r, 1])
            best = -1
            best_mean = 1e18
            gbest = -1
            gbest_mean = 1e18
            first_off = False
            for t in range(boards.shape[0]):
                j = lookup(keys, key_of_board(boards[t], True))
                m = 0.0
                for s in range(MAXR):
                    m += s * dist[j, s]
                if m < best_mean:
                    best_mean = m
                    best = j
                if tot[i] == 15:
                    if tot[j] < 15:
                        first_off = True
                    else:
                        gm = 0.0
                        for s in range(MAXR):
                            gm += s * gdist[j, s]
                        if gm < gbest_mean:
                            gbest_mean = gm
                            gbest = j
            p = probs[r]
            for s in range(MAXR - 1):
                dist[i, s + 1] += p * dist[best, s]
            dist[i, MAXR - 1] += p * dist[best, MAXR - 1]
            if tot[i] == 15:
                if first_off:
                    gdist[i, 1] += p
                else:
                    for s in range(MAXR - 1):
                        gdist[i, s + 1] += p * gdist[gbest, s]
                    gdist[i, MAXR - 1] += p * gdist[gbest, MAXR - 1]
    return dist, gdist


@njit(cache=True)
def build_two_sided(pos, keys, order_pairs, rolls, probs):
    n = pos.shape[0]
    # successor lists per (position, roll)
    nr = rolls.shape[0]
    start = np.zeros((n, nr + 1), dtype=np.int64)
    flat = np.empty(n * nr * 256, dtype=np.int64)
    m = 0
    for i in range(n):
        for r in range(nr):
            start[i, r] = m
            boards = _succ(pos[i], rolls[r, 0], rolls[r, 1])
            for t in range(boards.shape[0]):
                flat[m] = lookup(keys, key_of_board(boards[t], True))
                m += 1
        start[i, nr] = m
    V = np.zeros((n, n), dtype=np.float64)
    empty = lookup(keys, 0)
    for q in range(order_pairs.shape[0]):
        i = order_pairs[q, 0]
        j = order_pairs[q, 1]
        if i == empty:
            V[i, j] = 1.0  # (unreachable in play) mover already finished
            continue
        if j == empty:
            V[i, j] = 0.0
            continue
        v = 0.0
        for r in range(nr):
            best = 0.0
            e = start[i, r + 1] if r + 1 < nr else start[i, nr]
            for t in range(start[i, r], e):
                k = flat[t]
                w = 1.0 if k == empty else 1.0 - V[j, k]
                if w > best:
                    best = w
            v += probs[r] * best
        V[i, j] = v
    return V


def build(path=DATA):
    import time
    t = time.time()
    pos1 = enumerate_positions(15)
    keys1 = np.array([key_of(p) for p in pos1], dtype=np.int64)
    o = np.argsort(keys1)
    pos1, keys1 = pos1[o], keys1[o]
    pips1 = (pos1 * np.arange(1, 7)).sum(axis=1)
    order1 = np.argsort(pips1, kind="stable")
    dist, gdist = build_one_sided(pos1, keys1, order1, ROLLS, ROLL_PROBS)
    t1 = time.time() - t
    pos2 = enumerate_positions(6)
    keys2 = np.array([key_of(p) for p in pos2], dtype=np.int64)
    o = np.argsort(keys2)
    pos2, keys2 = pos2[o], keys2[o]
    pips2 = (pos2 * np.arange(1, 7)).sum(axis=1)
    n2 = len(pos2)
    ii, jj = np.meshgrid(np.arange(n2), np.arange(n2), indexing="ij")
    ii, jj = ii.ravel(), jj.ravel()
    order_pairs = np.stack([ii, jj], axis=1)[np.argsort(pips2[ii] + pips2[jj], kind="stable")]
    V = build_two_sided(pos2, keys2, order_pairs, ROLLS, ROLL_PROBS)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, keys1=keys1, dist=dist.astype(np.float32), gdist=gdist.astype(np.float32),
                        keys2=keys2, V=V.astype(np.float32))
    return {"one_sided_positions": len(pos1), "two_sided_positions": n2 * n2,
            "one_sided_seconds": round(t1, 1), "total_seconds": round(time.time() - t, 1)}


# ---------------------------------------------------------------- evaluation

@njit(cache=True)
def is_bearoff(b):
    """Both sides have all remaining checkers in their own home boards, none on the bar."""
    if b[25] > 0 or b[0] > 0:
        return False
    for i in range(7, 25):
        if b[i] > 0:
            return False
    for i in range(1, 19):
        if b[i] < 0:
            return False
    return True


@njit(cache=True)
def bearoff_probs(b, keys1, dist, gdist, keys2, V, out):
    """Cubeless outcome probabilities for the player on roll in a bearoff position.
    Returns True if exact (two-sided), False if one-sided approximation."""
    km = key_of_board(b, True)
    ko = key_of_board(b, False)
    i2 = lookup(keys2, km)
    j2 = lookup(keys2, ko)
    if i2 >= 0 and j2 >= 0:
        out[0] = V[i2, j2]
        out[1] = 0.0; out[2] = 0.0; out[3] = 0.0; out[4] = 0.0
        return True
    i = lookup(keys1, km)
    j = lookup(keys1, ko)
    pm = dist[i]
    po = dist[j]
    # P(opp needs >= n rolls)
    tail = np.zeros(MAXR + 1, dtype=np.float64)
    for s in range(MAXR - 1, -1, -1):
        tail[s] = tail[s + 1] + po[s]
    win = 0.0
    for n in range(1, MAXR):
        win += pm[n] * tail[n]
    win = min(max(win, 0.0), 1.0)  # float32 storage rounding
    out[0] = win
    # gammons: only if the loser still has all 15 checkers
    mc = 0
    oc = 0
    for k in range(6):
        mc += b[k + 1]
        oc += -b[24 - k]
    wg = 0.0
    if oc == 15:
        gt = np.zeros(MAXR + 1, dtype=np.float64)
        for s in range(MAXR - 1, -1, -1):
            gt[s] = gt[s + 1] + gdist[j, s]
        for n in range(1, MAXR):
            wg += pm[n] * gt[n]  # opp gets none off in its first n-1 rolls
    lg = 0.0
    if mc == 15:
        gt = np.zeros(MAXR + 1, dtype=np.float64)
        for s in range(MAXR - 1, -1, -1):
            gt[s] = gt[s + 1] + gdist[i, s]
        for n in range(1, MAXR):
            if n + 1 <= MAXR:
                lg += po[n] * gt[n + 1]  # I get none off in my first n rolls
    out[1] = min(wg, win)
    out[2] = 0.0
    out[3] = min(lg, 1.0 - win)
    out[4] = 0.0
    return False


class Bearoff:
    _inst = None

    def __init__(self, path=DATA):
        z = np.load(path)
        self.keys1, self.dist, self.gdist = z["keys1"], z["dist"].astype(np.float64), z["gdist"].astype(np.float64)
        self.keys2, self.V = z["keys2"], z["V"].astype(np.float64)

    @classmethod
    def get(cls):
        if cls._inst is None and os.path.exists(DATA):
            cls._inst = cls()
        return cls._inst

    def probs(self, b):
        out = np.zeros(5)
        exact = bearoff_probs(np.asarray(b, dtype=np.int8), self.keys1, self.dist, self.gdist,
                              self.keys2, self.V, out)
        return out, exact

    def mean_rolls(self, b, mine=True):
        i = lookup(self.keys1, key_of_board(np.asarray(b, dtype=np.int8), mine))
        return float((self.dist[i] * np.arange(MAXR)).sum())

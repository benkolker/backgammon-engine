"""Match equity table (MET), generated from an explicit, documented model.

We do not copy a published MET (e.g. Kazaross-XG2, shipped with GNU
Backgammon under the GPL). Instead the table is computed by dynamic
programming over a simplified game model:

  * A game is a random walk of the leader-independent winning chance p on a
    grid (41 points, 2.5% steps). Each turn p jumps by -4..+4 grid steps with
    a fixed symmetric distribution; larger jumps model "market losers".
  * A fraction G of decisive results are gammons (backgammons ignored).
  * Pre-Crawford games use a live doubling cube: the player with access may
    double before rolling; the opponent takes (cube doubles, they own it) or
    passes; all decisions are optimal with respect to match winning chances.
  * The Crawford game is cubeless with p = 0.5 and gammon rate G.
  * Post-Crawford, the trailer doubles at the first opportunity; the leader
    takes or (free-)drops, whichever is better; gammon rate G_post.

The result reproduces the familiar shape of published tables (e.g. 2-away
vs 4-away ~ 67-68% for the leader) but is a model, not measured from engine
play. RESEARCH_NOTES.md compares a few entries with published values.

Indices: met.pre[a, b] = P(player needing `a` points wins), opponent needs
`b`, at the start of a game, pre-Crawford for a, b >= 2. met.pre[1, b] is the
Crawford-game value. met.post[b] = P(leader at 1-away wins) post-Crawford
with trailer at b-away.
"""
import functools

import numpy as np
from numba import njit

GRID = 41
JUMPS = np.array([-4, -3, -2, -1, 0, 1, 2, 3, 4], dtype=np.int64)
JPROB = np.array([0.03, 0.06, 0.12, 0.22, 0.14, 0.22, 0.12, 0.06, 0.03], dtype=np.float64)
G_PRE = 0.22
G_POST = 0.22
MAXN = 25


@njit(cache=True)
def _step(V, i, jumps, jprob, lose_val, win_val):
    """Expected value after a roll from grid index i."""
    s = 0.0
    for k in range(jumps.shape[0]):
        j = i + jumps[k]
        if j <= 0:
            s += jprob[k] * lose_val
        elif j >= GRID - 1:
            s += jprob[k] * win_val
        else:
            s += jprob[k] * V[j]
    return s


@njit(cache=True)
def _solve_game(term, cubes, jumps, jprob):
    """term[c_index, 0] = MWC for A if A wins (single/gammon averaged) at cube cubes[c],
    term[c_index, 1] = MWC for A if B wins. term[c,2] = A's MWC if B passes a double
    of cube c (A wins c points), term[c,3] = A's MWC if A passes B's double.
    Returns V[c, owner(0 centre,1 A,2 B), turn(0 A,1 B), grid]."""
    nc = cubes.shape[0]
    V = np.full((nc, 3, 2, GRID), 0.5)
    for ci in range(nc - 1, -1, -1):
        for owner in range(3):
            if ci == 0 and owner != 0:
                continue
            if ci > 0 and owner == 0:
                continue
            for it in range(2000):
                delta = 0.0
                for turn in range(2):
                    for i in range(1, GRID - 1):
                        # value of rolling now (the other side moves next)
                        roll = _step(V[ci, owner, 1 - turn], i, jumps, jprob, term[ci, 1], term[ci, 0])
                        v = roll
                        can_double = ci + 1 < nc
                        if turn == 0 and can_double and (owner == 0 or owner == 1):
                            take = _step(V[ci + 1, 2, 1], i, jumps, jprob, term[ci + 1, 1], term[ci + 1, 0])
                            dbl = min(take, term[ci, 2])  # B minimises A's MWC
                            if dbl > v:
                                v = dbl
                        elif turn == 1 and can_double and (owner == 0 or owner == 2):
                            take = _step(V[ci + 1, 1, 0], i, jumps, jprob, term[ci + 1, 1], term[ci + 1, 0])
                            dbl = max(take, term[ci, 3])  # A maximises
                            if dbl < v:
                                v = dbl
                        d = abs(v - V[ci, owner, turn, i])
                        if d > delta:
                            delta = d
                        V[ci, owner, turn, i] = v
                if delta < 1e-10:
                    break
    return V


class MET:
    def __init__(self, maxn=MAXN):
        self.maxn = maxn
        self.post = np.zeros(maxn + 1)
        self.pre = np.full((maxn + 1, maxn + 1), np.nan)
        self._build()

    def _after(self, a, b, a_prev, b_prev):
        """MWC for A after a game moves the score from (a_prev, b_prev) to (a, b)."""
        if a <= 0:
            return 1.0
        if b <= 0:
            return 0.0
        if a == 1 and b == 1:
            return 0.5
        if a == 1:
            return self.pre[1, b] if a_prev > 1 else self.post[b]
        if b == 1:
            return 1.0 - (self.pre[1, a] if b_prev > 1 else self.post[a])
        return self.pre[a, b]

    def _build(self):
        n = self.maxn
        def pc(x):  # leader's MWC post-Crawford, trailer x-away
            return 0.0 if x <= 0 else (0.5 if x == 1 else self.post[x])
        self.post[0] = 0.0
        self.post[1] = 0.5
        for b in range(2, n + 1):
            # trailer doubles at once; leader takes (cube 2) or drops (trailer +1)
            take = 0.5 + 0.5 * ((1 - G_POST) * pc(b - 2) + G_POST * pc(b - 4))
            drop = pc(b - 1)
            self.post[b] = max(take, drop)
        # Crawford game: cubeless
        self.pre[1, 1] = 0.5
        for b in range(2, n + 1):
            self.pre[1, b] = 0.5 + 0.5 * ((1 - G_PRE) * pc(b - 1) + G_PRE * pc(b - 2))
            self.pre[b, 1] = 1 - self.pre[1, b]
        for total in range(4, 2 * n + 1):
            for a in range(2, n + 1):
                b = total - a
                if b < 2 or b > n:
                    continue
                self.pre[a, b] = self._game(a, b)

    def _game(self, a, b):
        cap = 1
        while cap < max(a, b):
            cap *= 2
        cubes = []
        c = 1
        while c <= cap:
            cubes.append(c)
            c *= 2
        cubes = np.array(cubes, dtype=np.int64)
        term = np.zeros((len(cubes), 4))
        for ci, c in enumerate(cubes):
            term[ci, 0] = (1 - G_PRE) * self._after(a - c, b, a, b) + G_PRE * self._after(a - 2 * c, b, a, b)
            term[ci, 1] = (1 - G_PRE) * self._after(a, b - c, a, b) + G_PRE * self._after(a, b - 2 * c, a, b)
            term[ci, 2] = self._after(a - c, b, a, b)
            term[ci, 3] = self._after(a, b - c, a, b)
        V = _solve_game(term, cubes, JUMPS, JPROB)
        mid = (GRID - 1) // 2
        return 0.5 * (V[0, 0, 0, mid] + V[0, 0, 1, mid])

    def mwc(self, a, b, crawford=False, post_crawford=False):
        """P(player needing a points wins the match), opponent needs b, at game start."""
        if a <= 0:
            return 1.0
        if b <= 0:
            return 0.0
        if a == 1 and b == 1:
            return 0.5
        if a == 1:
            return self.post[b] if post_crawford else self.pre[1, b]
        if b == 1:
            return 1.0 - (self.post[a] if post_crawford else self.pre[1, a])
        return self.pre[a, b]

    def after_game(self, a, b, pts_to_a, pts_to_b, crawford_game, post_crawford):
        """MWC for A after a game result, handling Crawford transitions."""
        na, nb = a - pts_to_a, b - pts_to_b
        if na <= 0:
            return 1.0
        if nb <= 0:
            return 0.0
        if na == 1 and nb == 1:
            return 0.5
        was_crawfordish = crawford_game or post_crawford or a == 1 or b == 1
        if na == 1:
            return self.post[nb] if was_crawfordish else self.pre[1, nb]
        if nb == 1:
            return 1.0 - (self.post[na] if was_crawfordish else self.pre[1, na])
        return self.pre[na, nb]


@functools.lru_cache(maxsize=1)
def default_met():
    """Table up to MAXN points, cached in data/met25.npz after the first build."""
    import os
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", f"met{MAXN}.npz")
    if os.path.exists(path):
        z = np.load(path)
        m = MET.__new__(MET)
        m.maxn, m.pre, m.post = MAXN, z["pre"], z["post"]
        return m
    m = MET(MAXN)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, pre=m.pre, post=m.post)
    return m

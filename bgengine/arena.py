"""Fast head-to-head matches (cubeless money games), Numba-compiled.

Players:
    KIND_NET        greedy 1-ply choice with a network (0-ply evaluation of each play)
    KIND_HEURISTIC  simple hand-written evaluation (baseline only)
    KIND_RANDOM     uniformly random legal play

Variance reduction: games are played in pairs with identical dice streams and
the players' seats swapped ("duplicate" dice). Result statistics are computed
over pair means, so the confidence interval is honest about the pairing.
"""
import math

import numpy as np
from numba import njit, prange

from .board import flip, NPOS, pip_counts
from .encoding import NFEAT, encode_sparse
from .movegen import legal_moves
from .nn import NOUT, forward_sparse, sanitize, invert, equity
from .rules import game_result, result_vector

KIND_NET = 0
KIND_HEURISTIC = 1
KIND_RANDOM = 2


@njit(cache=True)
def heuristic_score(b):
    """Higher is better for the player who just moved (b is from their view)."""
    s = 0.0
    mp, op = pip_counts(b)
    s += (op - mp) / 20.0
    s += 1.5 * b[0]  # opponent checkers on the bar
    for i in range(1, 25):
        v = b[i]
        if v >= 2:
            s += 0.4
            if i <= 6:
                s += 0.3
        elif v == 1:
            # blot exposure: opponent checkers move from my low points to my high
            # points, so a blot on i is hit from points below it (or from their bar)
            exposed = False
            for j in range(max(1, i - 11), i):
                if b[j] < 0:
                    exposed = True
                    break
            if b[0] > 0 and i <= 6:
                exposed = True
            if exposed:
                s -= 0.6 + (0.3 if i <= 6 else 0.0)
    return s


@njit(cache=True)
def choose_play(kind, W1, b1, W2, b2, boards, idx, val, hid, out, pm, po):
    n = boards.shape[0]
    if kind == KIND_RANDOM:
        return np.random.randint(0, n)
    best = 0
    best_s = -1e18
    for c in range(n):
        r = game_result(boards[c])
        if kind == KIND_NET:
            if r > 0:
                result_vector(r, pm)
            else:
                fb = flip(boards[c])
                k = encode_sparse(fb, idx, val)
                forward_sparse(W1, b1, W2, b2, idx, val, k, hid, out)
                for o in range(NOUT):
                    po[o] = out[o]
                sanitize(po)
                invert(po, pm)
            s = equity(pm)
        else:
            s = 1000.0 * r if r > 0 else heuristic_score(boards[c])
        if s > best_s:
            best_s = s
            best = c
    return best


@njit(cache=True)
def play_game(kindA, A1, Ab1, A2, Ab2, kindB, B1, Bb1, B2, Bb2, start, dice, a_first):
    """Returns points won by A (negative if B won)."""
    HA = Ab1.shape[0]
    HB = Bb1.shape[0]
    idx = np.empty(NFEAT, dtype=np.int64)
    val = np.empty(NFEAT, dtype=np.float32)
    hidA = np.empty(HA, dtype=np.float32)
    hidB = np.empty(HB, dtype=np.float32)
    out = np.empty(NOUT, dtype=np.float32)
    pm = np.empty(NOUT, dtype=np.float64)
    po = np.empty(NOUT, dtype=np.float64)
    b = start.copy()
    a_turn = a_first
    for t in range(dice.shape[0]):
        boards, _ = legal_moves(b, dice[t, 0], dice[t, 1])
        if a_turn:
            c = choose_play(kindA, A1, Ab1, A2, Ab2, boards, idx, val, hidA, out, pm, po)
        else:
            c = choose_play(kindB, B1, Bb1, B2, Bb2, boards, idx, val, hidB, out, pm, po)
        r = game_result(boards[c])
        if r > 0:
            return r if a_turn else -r
        b = flip(boards[c])
        a_turn = not a_turn
    return 0


@njit(cache=True, parallel=True)
def _run_pairs(kindA, A1, Ab1, A2, Ab2, kindB, B1, Bb1, B2, Bb2, start, seeds):
    npairs = seeds.shape[0]
    res = np.zeros((npairs, 2), dtype=np.int64)
    for g in prange(npairs):
        np.random.seed(seeds[g])
        dice = np.empty((1500, 2), dtype=np.int64)
        for t in range(1500):
            dice[t, 0] = np.random.randint(1, 7)
            dice[t, 1] = np.random.randint(1, 7)
        # first roll of a game cannot be a double; reroll like the real opening
        while dice[0, 0] == dice[0, 1]:
            dice[0, 1] = np.random.randint(1, 7)
        res[g, 0] = play_game(kindA, A1, Ab1, A2, Ab2, kindB, B1, Bb1, B2, Bb2, start, dice, True)
        res[g, 1] = play_game(kindA, A1, Ab1, A2, Ab2, kindB, B1, Bb1, B2, Bb2, start, dice, False)
    return res


_DUMMY = None


def _weights(player):
    global _DUMMY
    if player is None or isinstance(player, str):
        if _DUMMY is None:
            from .nn import Net
            _DUMMY = Net(hidden=1)
        kind = KIND_HEURISTIC if player == "heuristic" else KIND_RANDOM
        n = _DUMMY
    else:
        kind = KIND_NET
        n = player
    return kind, n.W1, n.b1, n.W2, n.b2


def head_to_head(a, b, npairs, seed=0):
    """a, b: Net, 'heuristic' or 'random'. Returns a stats dict (A's perspective)."""
    from .board import start_position
    rng = np.random.default_rng(seed)
    seeds = rng.integers(0, 2**31 - 1, size=npairs)
    ka = _weights(a)
    kb = _weights(b)
    res = _run_pairs(*ka, *kb, start_position(), seeds)
    return summarize(res)


def summarize(res):
    pair_means = res.mean(axis=1).astype(np.float64)
    n = len(pair_means)
    mean = float(pair_means.mean())
    sd = float(pair_means.std(ddof=1)) if n > 1 else float("nan")
    se = sd / math.sqrt(n) if n > 1 else float("nan")
    games = res.size
    wins = int((res > 0).sum())
    return {
        "pairs": n, "games": games,
        "ppg": mean, "ci95": 1.96 * se,
        "win_rate": wins / games,
        "gammons": int((np.abs(res) == 2).sum()), "backgammons": int((np.abs(res) == 3).sum()),
    }


def fmt(s):
    return (f"{s['ppg']:+.4f} ppg ±{s['ci95']:.4f} (95% CI), win {100*s['win_rate']:.1f}% "
            f"over {s['games']} games")

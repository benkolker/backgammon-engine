"""Board representation.

A position is a numpy int8 array of length 26, always from the point of view
of the player *on roll* ("me"):

    b[1..24]  checkers on point i.  > 0 = mine, < 0 = opponent's.
              Point 1 is my ace point; I move from 24 towards 1 and bear off below 1.
              Opponent's point i is my point 25 - i.
    b[25]     my checkers on the bar (>= 0)
    b[0]      opponent's checkers on the bar (>= 0)

Borne-off checkers are implied: 15 minus checkers on board and bar.
`flip` gives the same position from the opponent's point of view.
"""
import numpy as np
from numba import njit

NPOS = 26
BAR = 25
OPP_BAR = 0


def start_position():
    b = np.zeros(NPOS, dtype=np.int8)
    for p, n in ((24, 2), (13, 5), (8, 3), (6, 5)):
        b[p] = n
        b[25 - p] = -n
    return b


@njit(cache=True)
def flip(b):
    out = np.empty(NPOS, dtype=np.int8)
    for i in range(1, 25):
        out[i] = -b[25 - i]
    out[25] = b[0]
    out[0] = b[25]
    return out


@njit(cache=True)
def checkers_on_board(b):
    """(mine, opponent's) checkers still in play (board + bar)."""
    m = b[25]
    o = b[0]
    for i in range(1, 25):
        if b[i] > 0:
            m += b[i]
        elif b[i] < 0:
            o -= b[i]
    return m, o


@njit(cache=True)
def borne_off(b):
    m, o = checkers_on_board(b)
    return 15 - m, 15 - o


@njit(cache=True)
def pip_counts(b):
    m = 25 * b[25]
    o = 25 * b[0]
    for i in range(1, 25):
        if b[i] > 0:
            m += i * b[i]
        elif b[i] < 0:
            o += (25 - i) * (-b[i])
    return m, o


@njit(cache=True)
def is_contact(b):
    """True if the checkers can still interact (not a pure race)."""
    if b[25] > 0 or b[0] > 0:
        return True
    my_back = 0
    for i in range(24, 0, -1):
        if b[i] > 0:
            my_back = i
            break
    opp_back = 25
    for i in range(1, 25):
        if b[i] < 0:
            opp_back = i
            break
    return my_back > opp_back


@njit(cache=True)
def all_home(b):
    if b[25] > 0:
        return False
    for i in range(7, 25):
        if b[i] > 0:
            return False
    return True


def validate(b):
    """Raise ValueError if b is not a legal backgammon position."""
    b = np.asarray(b)
    if b.shape != (NPOS,):
        raise ValueError("position must have 26 entries")
    if b[25] < 0 or b[0] < 0:
        raise ValueError("bar counts must be non-negative")
    m, o = checkers_on_board(b.astype(np.int8))
    if m > 15 or o > 15:
        raise ValueError("more than 15 checkers for a player")
    if m == 0 and o == 0:
        raise ValueError("both players have borne off")
    return True


def to_string(b, names=("X", "O")):
    """Compact human-readable board, from the point of view of the player on roll (X)."""
    b = np.asarray(b)
    me, op = names
    def cell(i):
        v = int(b[i])
        if v > 0:
            return f"{v}{me}"
        if v < 0:
            return f"{-v}{op}"
        return "."
    top = " ".join(f"{i:>3}" for i in range(13, 25))
    topc = " ".join(f"{cell(i):>3}" for i in range(13, 25))
    bot = " ".join(f"{i:>3}" for i in range(12, 0, -1))
    botc = " ".join(f"{cell(i):>3}" for i in range(12, 0, -1))
    mo, oo = borne_off(b.astype(np.int8))
    mp, opp = pip_counts(b.astype(np.int8))
    lines = [
        top, topc, "",
        botc, bot,
        f"bar: {me}={int(b[25])} {op}={int(b[0])}   off: {me}={mo} {op}={oo}   pips: {me}={mp} {op}={opp}",
    ]
    return "\n".join(lines)

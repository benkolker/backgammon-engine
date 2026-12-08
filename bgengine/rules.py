"""Game termination and scoring."""
import numpy as np
from numba import njit

from .board import checkers_on_board


@njit(cache=True)
def game_result(b):
    """Result for the player who just moved, given the position b from that
    player's point of view *after* their move.

    Returns 0 if the game is not over, otherwise 1 (single), 2 (gammon) or
    3 (backgammon) won by that player.
    """
    m, o = checkers_on_board(b)
    if m > 0:
        return 0
    if o < 15:
        return 1
    # opponent has borne off nothing: gammon, backgammon if a checker is on the
    # bar or in the winner's home board
    if b[0] > 0:
        return 3
    for i in range(1, 7):
        if b[i] < 0:
            return 3
    return 2


@njit(cache=True)
def result_vector(r, out):
    """Outcome probabilities (win, wg, wbg, lg, lbg) for the winner of a result r>=1."""
    out[0] = 1.0
    out[1] = 1.0 if r >= 2 else 0.0
    out[2] = 1.0 if r >= 3 else 0.0
    out[3] = 0.0
    out[4] = 0.0


def check_dice(d1, d2):
    """Raise ValueError unless both dice are whole numbers from 1 to 6."""
    for d in (d1, d2):
        if isinstance(d, bool) or not isinstance(d, (int, np.integer)) or not 1 <= d <= 6:
            raise ValueError(f"impossible dice {d1}-{d2}: each die must be 1 to 6")


def points_won(result, cube=1, jacoby=False, cube_turned=False):
    """Points scored for a result (1/2/3) in money play at the given cube value.
    With the Jacoby rule, gammons and backgammons count single if the cube was
    never turned."""
    if jacoby and not cube_turned:
        result = 1
    return result * cube

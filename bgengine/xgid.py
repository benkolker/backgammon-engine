"""XGID position strings: board, cube, score and dice in one line.

    XGID=<26 chars>:<cube exp>:<cube owner>:<turn>:<dice>:<score X>:<score O>:<flags>:<length>:<max>

The 26 characters are the bar of O, points 1..24 as X numbers them, and the bar
of X; "-" is empty, A..O are 1..15 checkers of X, a..o of O. X is turn 1.
flags: in a match 1 = Crawford game; in money play 1 = Jacoby, 2 = beavers.
Cube owner 1 = X, -1 = O, 0 = centred.
"""
from dataclasses import dataclass

import numpy as np

from .board import flip, validate
from .cube import CubeState, CENTER, ME, OPP


@dataclass
class Position:
    board: np.ndarray            # from the player on roll
    cube: CubeState              # from the player on roll
    dice: tuple = None
    doubled: bool = False        # a double is waiting for an answer


def from_xgid(text):
    s = text.strip()
    if s.upper().startswith("XGID="):
        s = s[5:]
    f = s.split(":")
    if len(f) != 10 or len(f[0]) != 26:
        raise ValueError("XGID needs a 26-character position and nine fields")
    b = np.zeros(26, dtype=np.int8)
    for i, c in enumerate(f[0]):
        if c == "-":
            continue
        n = ord(c.upper()) - ord("A") + 1
        if not 1 <= n <= 15:
            raise ValueError(f"bad XGID position character {c!r}")
        if (i == 0 and c.isupper()) or (i == 25 and c.islower()):
            raise ValueError("XGID bar holds the wrong player's checkers")
        b[i] = n if c.isupper() or i == 0 else -n
    exp, owner, turn = int(f[1]), int(f[2]), int(f[3])
    if turn not in (1, -1) or owner not in (-1, 0, 1) or not 0 <= exp <= 10:
        raise ValueError("bad XGID cube or turn field")
    dice, doubled = None, False
    d = f[4].upper()
    if d in ("D", "B", "R"):
        doubled = True
    elif d != "00":
        if len(d) != 2 or any(x not in "123456" for x in d):
            raise ValueError("bad XGID dice")
        dice = (int(d[0]), int(d[1]))
    score = (int(f[5]), int(f[6]))
    flags, length = int(f[7]), int(f[8])
    if turn == -1:
        b = flip(b)
        score = score[::-1]
    mine = owner * turn
    kw = dict(value=2 ** exp, owner=CENTER if owner == 0 else (ME if mine == 1 else OPP))
    if length:
        away = (length - score[0], length - score[1])
        crawford = bool(flags & 1)
        kw.update(match_length=length, my_away=away[0], opp_away=away[1], crawford=crawford,
                  post_crawford=not crawford and 1 in away)
    else:
        kw.update(jacoby=bool(flags & 1), beavers=bool(flags & 2))
    validate(b)
    return Position(b, CubeState(**kw), dice, doubled)


def to_xgid(b, cs: CubeState = None, dice=None):
    """XGID with the player on roll as X."""
    cs = cs or CubeState()
    chars = []
    for i, v in enumerate(int(x) for x in b):
        if v == 0:
            chars.append("-")
        elif i == 0 or v < 0:
            chars.append(chr(ord("a") + abs(v) - 1))
        else:
            chars.append(chr(ord("A") + v - 1))
    owner = {CENTER: 0, ME: 1, OPP: -1}[cs.owner]
    if cs.match_length:
        score = (cs.match_length - cs.my_away, cs.match_length - cs.opp_away)
        flags = int(cs.crawford)
    else:
        score = (0, 0)
        flags = int(cs.jacoby) + 2 * int(cs.beavers)
    d = f"{dice[0]}{dice[1]}" if dice else "00"
    return (f"XGID={''.join(chars)}:{cs.value.bit_length() - 1}:{owner}:1:{d}:{score[0]}:{score[1]}:"
            f"{flags}:{cs.match_length}:10")

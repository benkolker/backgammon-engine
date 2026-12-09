"""Position import/export.

1. GNU Backgammon Position ID (14-char base64 of an 80-bit key). For each
   player, for points 1..24 then the bar (from that player's own ace point),
   write one '1' per checker and then a '0'; pad to 80 bits; pack bits
   little-endian into 10 bytes; base64 without padding. The start position
   gives "4HPwATDgc/ABMA" (verified in tests).

   Order of the two players: we encode the player NOT on roll first, then the
   player on roll, following gnubg's internal board layout (anBoard[0] =
   opponent, anBoard[1] = player on roll) as we recall it. We could not reach
   the gnubg manual to confirm this (see DEVELOPMENT_STATUS.md, known issues);
   use --swap-posid in the CLI if a gnubg ID imports mirrored.

2. Simple text format: 26 comma-separated integers in bgengine's own layout
   (see board.py), e.g. "0,-2,0,0,0,0,5,0,3,0,0,0,-5,5,0,0,0,-3,0,-5,0,0,0,0,2,0".
"""
import base64

import numpy as np

from .board import validate

SWAP_ORDER = False  # set True to encode the player on roll first


def _player_runs(b, me):
    runs = []
    for p in range(1, 25):
        if me:
            n = int(b[p]) if b[p] > 0 else 0
        else:
            n = int(-b[25 - p]) if b[25 - p] < 0 else 0
        runs.append(n)
    runs.append(int(b[25]) if me else int(b[0]))
    return runs


def to_position_id(b, swap=None):
    swap = SWAP_ORDER if swap is None else swap
    order = (True, False) if swap else (False, True)
    bits = []
    for me in order:
        for n in _player_runs(b, me):
            bits.extend([1] * n)
            bits.append(0)
    bits.extend([0] * (80 - len(bits)))
    data = bytearray(10)
    for i, bit in enumerate(bits[:80]):
        if bit:
            data[i // 8] |= 1 << (i % 8)
    return base64.b64encode(bytes(data)).decode("ascii").rstrip("=")


def from_position_id(pid, swap=None):
    swap = SWAP_ORDER if swap is None else swap
    s = pid.strip()
    data = base64.b64decode(s + "=" * (-len(s) % 4))
    if len(data) != 10:
        raise ValueError("position ID must decode to 10 bytes")
    bits = [(data[i // 8] >> (i % 8)) & 1 for i in range(80)]
    players = []
    pos = 0
    for _ in range(2):
        runs = []
        for _ in range(25):
            n = 0
            while pos < 80 and bits[pos] == 1:
                n += 1
                pos += 1
            pos += 1  # separator
            runs.append(n)
        players.append(runs)
    first, second = players
    mine, opp = (first, second) if swap else (second, first)
    b = np.zeros(26, dtype=np.int8)
    for p in range(1, 25):
        if mine[p - 1]:
            b[p] = mine[p - 1]
        if opp[p - 1]:
            if b[25 - p] != 0:
                raise ValueError("both players on the same point")
            b[25 - p] = -opp[p - 1]
    b[25] = mine[24]
    b[0] = opp[24]
    if sum(mine) > 15 or sum(opp) > 15:
        raise ValueError("more than 15 checkers")
    return b


def to_text(b):
    return ",".join(str(int(x)) for x in b)


def from_text(s):
    vals = [int(x) for x in s.replace(" ", "").split(",") if x != ""]
    if len(vals) != 26:
        raise ValueError("expected 26 integers")
    return np.array(vals, dtype=np.int8)


def parse_position(s):
    """Accept either a gnubg Position ID or the 26-integer text format."""
    s = s.strip()
    if s.upper().startswith("XGID="):
        from .xgid import from_xgid
        return from_xgid(s).board
    b = from_text(s) if "," in s else from_position_id(s)
    validate(b)
    return b

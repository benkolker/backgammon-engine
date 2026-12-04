"""GNU Backgammon position IDs (e.g. the start position is ``4HPwATDgc/ABMA``).

Encoding: for the player NOT on roll and then the player on roll, for each of
their 25 slots (points 1..24, then bar) write one 1-bit per checker followed
by a 0-bit. The 80 bits are packed little-endian into 10 bytes and written as
base64 without padding (14 characters).
"""
from __future__ import annotations

import base64

from .board import Position


def encode(pos: Position) -> str:
    me, opp = pos
    bits: list[int] = []
    for side in (opp, me):
        for n in side:
            bits.extend([1] * n)
            bits.append(0)
    bits.extend([0] * (80 - len(bits)))
    data = bytearray(10)
    for i, b in enumerate(bits[:80]):
        if b:
            data[i // 8] |= 1 << (i % 8)
    return base64.b64encode(bytes(data)).decode()[:14]


def decode(pid: str) -> Position:
    data = base64.b64decode(pid.strip() + "==")
    if len(data) != 10:
        raise ValueError("position ID must decode to 10 bytes")
    bits = [(data[i // 8] >> (i % 8)) & 1 for i in range(80)]
    sides: list[list[int]] = [[0] * 25, [0] * 25]
    s, slot = 0, 0
    for b in bits:
        if s > 1:
            break
        if b:
            sides[s][slot] += 1
        else:
            slot += 1
            if slot == 25:
                s, slot = s + 1, 0
    opp, me = sides
    return (tuple(me), tuple(opp))

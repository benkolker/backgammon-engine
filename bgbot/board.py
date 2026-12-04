"""Board representation and rules for standard backgammon.

A position is a pair ``(me, opp)`` of 25-tuples, always seen from the side
of the player on roll:

* ``side[i]`` for ``i`` in 0..23 is the number of that player's checkers on
  their own point ``i + 1`` (point 1 is deepest in their home board).
* ``side[24]`` is the number of that player's checkers on the bar.
* Checkers borne off are ``15 - sum(side)``.

Both players count points from their own side, so my point ``p`` is the
opponent's point ``25 - p``. This matches GNU Backgammon's board layout
(gnubg's board tuple is ``(opp, me)``), which keeps cross-checking simple.

A move is a tuple of ``(from, to)`` steps using gnubg's numbering:
``from`` 25 = bar, ``to`` 0 = borne off.
"""
from __future__ import annotations

from typing import Iterable

BAR = 24
CHECKERS = 15

START_SIDE: tuple[int, ...] = (
    0, 0, 0, 0, 0, 5, 0, 3, 0, 0, 0, 0,
    5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2,
    0,
)
START: tuple[tuple[int, ...], tuple[int, ...]] = (START_SIDE, START_SIDE)

Side = tuple[int, ...]
Position = tuple[Side, Side]
Step = tuple[int, int]
Move = tuple[Step, ...]


def swap(pos: Position) -> Position:
    """The same position seen from the other player's side."""
    return (pos[1], pos[0])


def off(side: Side) -> int:
    return CHECKERS - sum(side)


def pips(side: Side) -> int:
    return sum((i + 1) * n for i, n in enumerate(side))


def validate(pos: Position) -> None:
    """Raise ValueError if ``pos`` is not a legal backgammon position."""
    me, opp = pos
    if len(me) != 25 or len(opp) != 25:
        raise ValueError("each side needs 25 entries")
    for side in pos:
        if any(n < 0 for n in side) or sum(side) > CHECKERS:
            raise ValueError("bad checker counts")
    for i in range(24):
        if me[i] and opp[23 - i]:
            raise ValueError(f"both players on point {i + 1}")


def game_over(pos: Position) -> bool:
    return sum(pos[0]) == 0 or sum(pos[1]) == 0


def result_points(winner: Side, loser: Side) -> int:
    """1 single, 2 gammon, 3 backgammon (cube value 1)."""
    if off(loser) > 0:
        return 1
    # Loser on the bar or in the winner's home board (winner's points 1-6
    # are the loser's points 19-24, indexes 18..23).
    if loser[BAR] or any(loser[18:24]):
        return 3
    return 2


# ---------------------------------------------------------------------------
# Move generation
# ---------------------------------------------------------------------------

def _step_targets(me: list[int], opp: list[int], die: int) -> list[int]:
    """Source points (1..25) from which a checker can move ``die`` pips."""
    if me[BAR]:
        t = 25 - die
        return [25] if opp[24 - t] < 2 else []
    sources = []
    all_home = sum(me[6:25]) == 0
    highest = 0
    if all_home:
        for i in range(5, -1, -1):
            if me[i]:
                highest = i + 1
                break
    for i in range(23, -1, -1):
        if not me[i]:
            continue
        p = i + 1
        t = p - die
        if t >= 1:
            if opp[24 - t] < 2:
                sources.append(p)
        elif all_home and (t == 0 or p == highest):
            sources.append(p)
    return sources


def _apply_step(me: list[int], opp: list[int], src: int, die: int) -> int:
    """Move one checker in place. Returns the destination (0 = off)."""
    me[src - 1] -= 1
    t = src - die
    if t <= 0:
        return 0
    me[t - 1] += 1
    oi = 24 - t
    if opp[oi] == 1:
        opp[oi] = 0
        opp[BAR] += 1
    return t


def legal_moves(pos: Position, dice: tuple[int, int]) -> list[tuple[Move, Position]]:
    """All legal moves for ``dice``, deduplicated by resulting position.

    Returns a list of ``(move, resulting_position)``; the resulting position
    is still seen from the mover's side (call :func:`swap` to hand it to the
    opponent). If no checker can move, returns ``[((), pos)]``.

    Rules enforced: use as many dice as possible; if only one die of a
    non-double can be used, use the larger when possible.
    """
    d1, d2 = dice
    if d1 == d2:
        orders = [(d1, d1, d1, d1)]
    else:
        orders = [(d1, d2), (d2, d1)]

    results: dict[Position, tuple[Move, tuple[int, ...]]] = {}
    best_len = 0

    def rec(me: list[int], opp: list[int], rest: tuple[int, ...],
            steps: list[Step], used: list[int]) -> None:
        nonlocal best_len
        extended = False
        if rest:
            die = rest[0]
            for src in _step_targets(me, opp, die):
                m2, o2 = me[:], opp[:]
                dst = _apply_step(m2, o2, src, die)
                steps.append((src, dst))
                used.append(die)
                rec(m2, o2, rest[1:], steps, used)
                steps.pop()
                used.pop()
                extended = True
        if not extended:
            n = len(steps)
            if n < best_len:
                return
            if n > best_len:
                best_len = n
                results.clear()
            key = (tuple(me), tuple(opp))
            if key not in results:
                results[key] = (tuple(steps), tuple(used))

    me0, opp0 = list(pos[0]), list(pos[1])
    for order in orders:
        rec(me0, opp0, order, [], [])

    if best_len == 0:
        return [((), pos)]
    if best_len == 1 and d1 != d2:
        big = max(d1, d2)
        if any(u[0] == big for _, u in results.values()):
            results = {k: v for k, v in results.items() if v[1][0] == big}
    return [(_canonical(mv), p) for p, (mv, _) in results.items()]


def _canonical(move: Move) -> Move:
    return tuple(sorted(move, key=lambda s: (-s[0], -s[1])))


def apply_move(pos: Position, move: Iterable[Step]) -> Position:
    """Apply a move given as (from, to) steps, without legality checks."""
    me, opp = list(pos[0]), list(pos[1])
    for src, dst in move:
        me[src - 1] -= 1
        if dst:
            me[dst - 1] += 1
            oi = 24 - dst
            if opp[oi] == 1:
                opp[oi] = 0
                opp[BAR] += 1
    return (tuple(me), tuple(opp))


def format_move(move: Move) -> str:
    if not move:
        return "(no move)"
    parts = []
    for src, dst in move:
        a = "bar" if src == 25 else str(src)
        b = "off" if dst == 0 else str(dst)
        parts.append(f"{a}/{b}")
    return " ".join(parts)


def parse_move(text: str) -> Move:
    steps = []
    for tok in text.replace(",", " ").split():
        a, b = tok.lower().split("/")
        src = 25 if a == "bar" else int(a)
        dst = 0 if b == "off" else int(b)
        steps.append((src, dst))
    return tuple(steps)

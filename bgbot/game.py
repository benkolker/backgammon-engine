"""Playing games between two bots (cubeless for now)."""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Protocol

from .board import START, Move, Position, game_over, legal_moves, result_points, swap


class Bot(Protocol):
    name: str

    def choose(self, pos: Position, dice: tuple[int, int],
               moves: list[tuple[Move, Position]]) -> int:
        """Return the index into ``moves`` of the chosen move."""
        ...


@dataclass
class GameRecord:
    points: int          # >0: seat 0 won that many points, <0: seat 1 won
    plies: int
    moves: list = field(default_factory=list)


def opening_roll(rng: random.Random) -> tuple[int, tuple[int, int]]:
    """Return (seat that moves first, dice for the first move)."""
    while True:
        a, b = rng.randint(1, 6), rng.randint(1, 6)
        if a != b:
            return (0 if a > b else 1), (a, b)


def play_game(bot0: Bot, bot1: Bot, rng: random.Random,
              start: Position = START, record: bool = False,
              max_plies: int = 10_000) -> GameRecord:
    """Play one cubeless game. Seat 0 is ``bot0``."""
    bots = (bot0, bot1)
    seat, dice = opening_roll(rng)
    pos = start
    plies = 0
    history = []
    while True:
        moves = legal_moves(pos, dice)
        idx = bots[seat].choose(pos, dice, moves) if len(moves) > 1 else 0
        move, after = moves[idx]
        if record:
            history.append((seat, dice, move))
        plies += 1
        if sum(after[0]) == 0:
            pts = result_points(after[0], after[1])
            return GameRecord(pts if seat == 0 else -pts, plies, history)
        if plies >= max_plies:
            raise RuntimeError("game did not finish")
        pos = swap(after)
        seat ^= 1
        dice = (rng.randint(1, 6), rng.randint(1, 6))


__all__ = ["Bot", "GameRecord", "play_game", "opening_roll", "game_over"]


@dataclass
class CubeGameRecord:
    points: int          # signed for seat 0, already multiplied by the cube
    cube: int
    passed: bool
    plies: int


def play_game_cube(bot0, bot1, rng: random.Random, start: Position = START,
                   max_cube: int = 64, max_plies: int = 10_000) -> CubeGameRecord:
    """One money game with the doubling cube (no Jacoby, no beavers).

    Bots may define ``offer_double(pos, cube, owner)`` and
    ``accept_double(pos, cube, owner)``. Both get the position from the side
    on roll (the would-be doubler) and ``owner`` relative to that side
    (cube.CENTER / ME / OPP) before the double. Bots without them never double
    and always take.
    """
    from .cube import CENTER, ME, OPP

    bots = (bot0, bot1)
    seat, dice = opening_roll(rng)
    pos, cube, owner_seat = start, 1, None       # owner_seat None = centred
    plies = 0
    first = True
    while True:
        if not first:
            if cube < max_cube and owner_seat in (None, seat):
                rel = CENTER if owner_seat is None else ME
                offer = getattr(bots[seat], "offer_double", None)
                if offer and offer(pos, cube, rel):
                    accept = getattr(bots[seat ^ 1], "accept_double", None)
                    if accept is not None and not accept(pos, cube, rel):
                        return CubeGameRecord(cube if seat == 0 else -cube, cube, True, plies)
                    cube *= 2
                    owner_seat = seat ^ 1
            dice = (rng.randint(1, 6), rng.randint(1, 6))
        first = False
        moves = legal_moves(pos, dice)
        idx = bots[seat].choose(pos, dice, moves) if len(moves) > 1 else 0
        _, after = moves[idx]
        plies += 1
        if sum(after[0]) == 0:
            pts = result_points(after[0], after[1]) * cube
            return CubeGameRecord(pts if seat == 0 else -pts, cube, False, plies)
        if plies >= max_plies:
            raise RuntimeError("game did not finish")
        pos = swap(after)
        seat ^= 1

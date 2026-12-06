"""Baseline bots.

* :class:`RandomBot` picks a uniformly random legal move.
* :class:`HeuristicBot` scores each resulting position with a small
  hand-written linear evaluation (pips, blot exposure, points, primes,
  anchors). It is a sparring partner and a floor for later engines, not an
  attempt at strong play.
* :class:`GnubgBot` (optional) asks GNU Backgammon for its move. It is used
  as an independent reference opponent; see ``bgbot/external``.
"""
from __future__ import annotations

import random

from .board import BAR, Move, Position, off, pips

# Number of the 36 rolls that hit a single blot at a given distance when
# nothing blocks (standard table). Index = distance.
SHOTS = [0, 11, 12, 14, 15, 15, 17, 6, 6, 5, 3, 2, 3, 0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 0, 1]


class RandomBot:
    name = "random"

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)

    def choose(self, pos, dice, moves) -> int:
        return self.rng.randrange(len(moves))


def is_contact(pos: Position) -> bool:
    me, opp = pos
    my_back = max((i + 1 for i in range(25) if me[i]), default=0)
    opp_back = max((i + 1 for i in range(25) if opp[i]), default=0)
    return my_back + opp_back > 25


def heuristic_score(pos: Position) -> float:
    """Score of ``pos`` for the side ``pos[0]`` after it has moved."""
    me, opp = pos
    pip_diff = pips(opp) - pips(me)
    if not is_contact(pos):
        return 0.1 * pip_diff + 1.0 * (off(me) - off(opp))

    score = 0.02 * pip_diff
    # Blot exposure: for each of my blots, the best single attacker's shot
    # count, times what being hit costs in pips.
    attackers = [(25 - (j + 1)) for j in range(24) if opp[j]]  # my coords
    if opp[BAR]:
        attackers.append(0)
    risk = 0.0
    for i in range(24):
        if me[i] != 1:
            continue
        p = i + 1
        shots = max((SHOTS[p - a] for a in attackers if 0 < p - a < 25), default=0)
        risk += shots / 36.0 * (25 - p) / 25.0
    score -= 1.2 * risk

    # Made points; home and bar points count more.
    point_value = [0.0] * 24
    for i in range(24):
        if me[i] >= 2:
            p = i + 1
            if p <= 6:
                point_value[i] = (0.25, 0.3, 0.45, 0.6, 0.75, 0.7)[i]
            elif p == 7:
                point_value[i] = 0.55
            elif p >= 19:
                point_value[i] = (0.5, 0.6, 0.55, 0.45, 0.35, 0.3)[p - 19]  # anchors
            else:
                point_value[i] = 0.15
    score += sum(point_value)

    # Longest run of made points between my points 1 and 12 (a prime).
    run = best = 0
    for i in range(12):
        run = run + 1 if me[i] >= 2 else 0
        best = max(best, run)
    score += 0.15 * best * best / 6

    # Opponent on the bar, and stacking.
    score += 0.4 * opp[BAR]
    score -= 0.05 * sum(max(0, n - 3) for n in me[:24])
    return score


class HeuristicBot:
    name = "heuristic"

    def choose(self, pos, dice, moves) -> int:
        best, best_i = float("-inf"), 0
        for i, (_, after) in enumerate(moves):
            s = heuristic_score(after)
            if s > best:
                best, best_i = s, i
        return best_i


class GnubgBot:
    """GNU Backgammon as an opponent (needs the ``gnubg`` package)."""

    def __init__(self, plies: int = 0) -> None:
        import gnubg  # noqa: F401  (imported lazily; optional dependency)

        self._g = gnubg
        self.plies = plies
        self.name = f"gnubg-{plies}ply"
        self._ec = gnubg.eval_context(0, plies, 1, 1 if plies else 0, 0)
        self._ci = gnubg.cube_info()

    def choose(self, pos, dice, moves) -> int:
        from .board import apply_move

        flat = self._g.find_best_move((pos[1], pos[0]), self._ci, self._ec, dice)
        steps: Move = tuple((flat[i], flat[i + 1]) for i in range(0, len(flat), 2))
        target = apply_move(pos, steps)
        for i, (_, after) in enumerate(moves):
            if after == target:
                return i
        raise RuntimeError(f"gnubg move {steps} not among our legal moves")

    # --- cube (money play, no Jacoby, no beavers) ---
    def _cf(self, pos, cube, owner):
        from .cube import CENTER, ME
        g_owner = -1 if owner == CENTER else (0 if owner == ME else 1)
        ci = self._g.cube_info(cube, g_owner, 0, 0, (0, 0), 0, 0, 0, 0)
        ec = self._g.eval_context(1, self.plies, 1, 1 if self.plies else 0, 0)
        return self._g.cf_evaluate((pos[1], pos[0]), ci, ec)

    def offer_double(self, pos, cube, owner) -> bool:
        r = self._cf(pos, cube, owner)
        return min(r[2], r[3]) > r[1]

    def accept_double(self, pos, cube, owner) -> bool:
        r = self._cf(pos, cube, owner)
        return r[2] <= r[3]


def make_bot(spec: str):
    """Build a bot: random, heuristic, gnubg0/1/2, net:<path.npz> (0-ply) or net1:<path.npz> (1-ply)."""
    if spec == "random":
        return RandomBot()
    if spec == "heuristic":
        return HeuristicBot()
    if spec.startswith(("net:", "net1:", "netnc:")):
        from .net import Net, NetBot, SearchBot
        kind, path = spec.split(":", 1)
        if kind == "netnc":   # same net, but never doubles and always takes
            bot = NetBot(Net.load(path), name=f"net-nocube({path})")
            bot.offer_double = lambda *a: False
            bot.accept_double = lambda *a: True
            return bot
        if kind == "net1":
            return SearchBot(Net.load(path), name=f"net1ply({path})")
        return NetBot(Net.load(path), name=f"net({path})")
    if spec.startswith("gnubg"):
        return GnubgBot(int(spec[5:] or 0))
    raise ValueError(f"unknown bot {spec!r}")

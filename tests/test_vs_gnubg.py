"""Cross-check move generation against GNU Backgammon on positions from real games.

Skipped when the optional ``gnubg`` package is not installed.
"""
import random

import pytest

gnubg = pytest.importorskip("gnubg")

from bgbot import posid  # noqa: E402
from bgbot.board import START, apply_move, legal_moves, swap  # noqa: E402
from bgbot.bots import HeuristicBot, RandomBot  # noqa: E402

EC = gnubg.eval_context(0, 0, 1, 0, 0)
CI = gnubg.cube_info()


def gnubg_results(pos, dice):
    out = set()
    for m in gnubg.find_best_moves((pos[1], pos[0]), CI, EC, dice):
        flat = m["move"]
        out.add(apply_move(pos, [(flat[i], flat[i + 1]) for i in range(0, len(flat), 2)]))
    return out or {pos}


def sample_positions(n, seed):
    rng = random.Random(seed)
    bots = [RandomBot(seed), HeuristicBot()]
    out = []
    while len(out) < n:
        pos, seat = START, 0
        while sum(pos[0]) and sum(pos[1]) and len(out) < n:
            dice = (rng.randint(1, 6), rng.randint(1, 6))
            out.append((pos, dice))
            moves = legal_moves(pos, dice)
            _, after = moves[bots[seat].choose(pos, dice, moves) if len(moves) > 1 else 0]
            if not sum(after[0]):
                break
            pos, seat = swap(after), seat ^ 1
    return out


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_move_generation_matches_gnubg(seed):
    for pos, dice in sample_positions(1500, seed):
        ours = {a for _, a in legal_moves(pos, dice)}
        theirs = gnubg_results(pos, dice)
        assert ours == theirs, f"{posid.encode(pos)} dice {dice}"


def test_all_21_rolls_from_start_match_gnubg():
    for d1 in range(1, 7):
        for d2 in range(1, d1 + 1):
            assert {a for _, a in legal_moves(START, (d1, d2))} == gnubg_results(START, (d1, d2))


def test_position_id_matches_gnubg():
    for pos, _ in sample_positions(500, 9):
        assert posid.encode(pos) == gnubg.position_id((pos[1], pos[0]))
        assert posid.decode(posid.encode(pos)) == pos

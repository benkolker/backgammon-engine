"""Real integration tests against gnubg-cli (skipped if it is not installed)."""
import numpy as np
import pytest

from bgengine.board import start_position, flip
from bgengine.gnubg import Gnubg, find_cli
from bgengine.movegen import legal_moves
from bgengine.rules import game_result

pytestmark = pytest.mark.skipif(find_cli() is None, reason="gnubg-cli not installed")


def positions(n, seed=3):
    rng = np.random.default_rng(seed)
    b, out = start_position(), []
    while len(out) < n:
        boards, _ = legal_moves(b, int(rng.integers(1, 7)), int(rng.integers(1, 7)))
        nb = boards[rng.integers(len(boards))]
        if game_result(nb):
            b = start_position()
            continue
        b = flip(nb)
        out.append(b)
    return out


def test_evaluate_money_and_match():
    g = Gnubg(0)
    s = [int(x) for x in start_position()]
    money, match = g.evaluate([{"board": s}, {"board": s, "away1": 3, "away2": 5}])
    assert money["probs"][0] == pytest.approx(0.52, abs=0.02)
    assert money["probs"] == pytest.approx(match["probs"], abs=1e-3)
    assert money["should_take"] and not money["should_double"]
    assert match["eq_nd"] != money["eq_nd"]


def test_ranked_moves_are_legal_on_many_positions():
    g = Gnubg(0)
    rng = np.random.default_rng(4)
    items = [({"board": [int(x) for x in b]}, int(rng.integers(1, 7)), int(rng.integers(1, 7)))
             for b in positions(150)]
    for (q, d1, d2), moves in zip(items, g.rank(items)):
        legal = {x.tobytes() for x in legal_moves(np.array(q["board"], np.int8), d1, d2)[0]}
        if len(legal) > 1:
            assert moves
        assert all(m[0].tobytes() in legal for m in moves), (q, d1, d2)

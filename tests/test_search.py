import os

import numpy as np
import pytest

from bgengine.bearoff import DATA
from bgengine.engine import Engine, DEFAULT_MODEL
from bgengine.board import flip

pytestmark = pytest.mark.skipif(not (os.path.exists(DATA) and os.path.exists(DEFAULT_MODEL)),
                                reason="needs bearoff DB and a model")


def B(mine, opp):
    b = np.zeros(26, dtype=np.int8)
    for p, n in mine.items():
        b[p] = n
    for p, n in opp.items():
        b[25 - p] = -n
    return b


@pytest.fixture(scope="module")
def eng():
    return Engine()


def test_one_ply_matches_exact_bearoff(eng):
    """In two-sided-DB positions, a 1-ply lookahead over exact values must
    reproduce the exact value (the DB is itself a full expectimax)."""
    rng = np.random.default_rng(11)
    for _ in range(30):
        m = {p: 0 for p in range(1, 7)}
        o = {p: 0 for p in range(1, 7)}
        for _ in range(rng.integers(1, 7)):
            m[int(rng.integers(1, 7))] += 1
        for _ in range(rng.integers(1, 7)):
            o[int(rng.integers(1, 7))] += 1
        b = B(m, o)
        p0 = eng.evaluate(b, 0)
        p1 = eng.evaluate(b, 1)
        assert p1[0] == pytest.approx(p0[0], abs=2e-6)


def test_rollout_agrees_with_exact_bearoff(eng):
    b = B({6: 2, 5: 1}, {4: 2, 2: 1})
    exact = eng.evaluate(b, 0)[0]
    m, se, eq, ese = eng.rollout_play(flip(b), trials=3600, seed=5)
    # rollout of the position "after the opponent moved" = position b with us on roll
    assert 1 - m[0] == pytest.approx(exact, abs=4 * se[0] + 0.01)


def test_analyze_orders_and_terminal(eng):
    b = B({1: 1}, {6: 15})  # we can bear off the last checker: gammon win
    c = eng.analyze_move(b, 3, 1, ply=1)
    assert c[0].equity == pytest.approx(2.0)
    assert c[0].text.endswith("off")


def test_plies_agree_roughly_on_opening(eng):
    from bgengine.board import start_position
    b = start_position()
    p0, p1 = eng.evaluate(b, 0), eng.evaluate(b, 1)
    assert abs(p0[0] - p1[0]) < 0.05
    assert 0.4 < p1[0] < 0.6

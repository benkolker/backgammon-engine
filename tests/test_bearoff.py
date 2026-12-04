import numpy as np
import pytest

from bgengine.bearoff import Bearoff, is_bearoff, DATA
import os

pytestmark = pytest.mark.skipif(not os.path.exists(DATA), reason="run tools/build_bearoff.py first")


def B(mine, opp):
    b = np.zeros(26, dtype=np.int8)
    for p, n in mine.items():
        b[p] = n
    for p, n in opp.items():  # opponent points given in THEIR numbering (1 = their ace)
        b[25 - p] = -n
    return b


def test_one_checker_on_six_vs_one_on_ace():
    bo = Bearoff.get()
    p, exact = bo.probs(B({6: 1}, {1: 1}))
    assert exact
    assert p[0] == pytest.approx(27 / 36, abs=1e-6)


def test_trivial_win():
    bo = Bearoff.get()
    p, _ = bo.probs(B({1: 1}, {6: 3}))
    assert p[0] == pytest.approx(1.0)


def test_gammon_when_loser_has_fifteen():
    bo = Bearoff.get()
    p, exact = bo.probs(B({1: 1}, {6: 15}))
    assert not exact
    assert p[0] == pytest.approx(1.0)
    assert p[1] == pytest.approx(1.0)


def test_one_sided_mean_rolls_simple():
    bo = Bearoff.get()
    assert bo.mean_rolls(B({1: 1}, {})) == pytest.approx(1.0)
    assert bo.mean_rolls(B({1: 2}, {})) == pytest.approx(1.0)
    # 4 checkers on the ace: one roll if doubles (1/6), else two rolls
    assert bo.mean_rolls(B({1: 4}, {})) == pytest.approx(1 / 6 + 2 * 5 / 6)


def test_symmetry_and_consistency():
    bo = Bearoff.get()
    rng = np.random.default_rng(3)
    for _ in range(200):
        m = {p: 0 for p in range(1, 7)}
        o = {p: 0 for p in range(1, 7)}
        for _ in range(rng.integers(1, 15)):
            m[int(rng.integers(1, 7))] += 1
        for _ in range(rng.integers(1, 15)):
            o[int(rng.integers(1, 7))] += 1
        b = B(m, o)
        assert is_bearoff(b)
        p, _ = bo.probs(b)
        assert 0 <= p[0] <= 1
        assert p[1] <= p[0] + 1e-9 and p[3] <= 1 - p[0] + 1e-9


def test_one_sided_close_to_two_sided():
    """Where both apply, the one-sided approximation should be within ~2% of exact."""
    from bgengine.bearoff import bearoff_probs
    bo = Bearoff.get()
    rng = np.random.default_rng(5)
    worst = 0.0
    for _ in range(300):
        m = {p: 0 for p in range(1, 7)}
        o = {p: 0 for p in range(1, 7)}
        for _ in range(rng.integers(1, 7)):
            m[int(rng.integers(1, 7))] += 1
        for _ in range(rng.integers(1, 7)):
            o[int(rng.integers(1, 7))] += 1
        b = B(m, o)
        exact, _ = bo.probs(b)
        out = np.zeros(5)
        # force one-sided by passing an empty two-sided key table
        bearoff_probs(b, bo.keys1, bo.dist, bo.gdist, np.array([-1], dtype=np.int64), bo.V, out)
        worst = max(worst, abs(out[0] - exact[0]))
    assert worst < 0.03

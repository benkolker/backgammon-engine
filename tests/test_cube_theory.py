"""Cube and Position ID regression tests against known theory."""
import numpy as np
import pytest

from bgengine.board import start_position
from bgengine.cube import (CubeState, CENTER, ME, OPP, live_owner, match_decision,
                           money_decision)
from bgengine.met import default_met
from bgengine.posid import from_position_id, to_position_id


def P(win, wg=0.0, wb=0.0, lg=0.0, lb=0.0):
    return np.array([win, wg, wb, lg, lb])


def test_money_take_point_dead_and_live():
    # no gammons: take point is 25% with a dead cube, 20% with a fully live one
    for x, tp in ((0.0, 0.25), (1.0, 0.20)):
        assert money_decision(P(1 - tp - 0.005), CubeState(), x).take
        assert not money_decision(P(1 - tp + 0.005), CubeState(), x).take


def test_live_owner():
    assert live_owner(1, CENTER, 5, 5) == CENTER
    assert live_owner(2, OPP, 5, 2) is None      # owner needs 2: redoubling gains nothing
    assert live_owner(2, ME, 2, 5) is None
    assert live_owner(2, CENTER, 2, 5) == OPP
    assert live_owner(2, CENTER, 5, 2) == ME
    assert live_owner(1, CENTER, 5, 5, crawford=True) is None


def test_owner_with_dead_cube_gets_no_redouble_value():
    # opponent needs 2 and owns a 2-cube: their efficiency must not matter
    met = default_met()
    cs = CubeState(value=1, match_length=7, my_away=5, opp_away=2)
    p = P(0.6, 0.1, 0.0, 0.1, 0.0)
    assert match_decision(p, cs, met, 0.0).dt == pytest.approx(match_decision(p, cs, met, 1.0).dt)


def test_post_crawford_leader_never_doubles():
    cs = CubeState(match_length=5, my_away=1, opp_away=4, post_crawford=True)
    for w in (0.3, 0.5, 0.8, 0.95):
        assert not match_decision(P(w), cs, default_met(), 0.68).double


def test_post_crawford_trailer_doubles():
    cs = CubeState(match_length=5, my_away=3, opp_away=1, post_crawford=True)
    assert match_decision(P(0.5, 0.1, 0.0, 0.1, 0.0), cs, default_met(), 0.68).double


def test_double_match_point_has_no_equity_gain():
    cs = CubeState(match_length=3, my_away=1, opp_away=1)
    d = match_decision(P(0.6), cs, default_met(), 0.68)
    assert d.nd == pytest.approx(0.6)


def test_beaver_lowers_value_of_a_bad_double():
    p = P(0.45)
    plain = money_decision(p, CubeState(value=1), 0.68)
    beaver = money_decision(p, CubeState(value=1, beavers=True), 0.68)
    assert beaver.beaver and beaver.take and not beaver.double and not plain.double


def test_asymmetric_position_id_order():
    # ID copied out of gnubg after an opening 3-1 made the 5 point, other player
    # on roll (bug-gnubg mailing list, January 2013). The player on roll still has
    # the starting formation; the mover has 2/4/2/5/2 on their 5,6,8,13,24.
    b = from_position_id("sGfwATDgc/ABMA")
    assert {i: int(b[i]) for i in range(26) if b[i] > 0} == {6: 5, 8: 3, 13: 5, 24: 2}
    assert {25 - i: int(-b[i]) for i in range(26) if b[i] < 0} == {5: 2, 6: 4, 8: 2, 13: 5, 24: 2}
    assert to_position_id(b) == "sGfwATDgc/ABMA"
    assert not np.array_equal(b, start_position())


def test_long_match_approaches_money_play():
    # at 15-away all, match cube action should agree with money play away from the boundaries
    from bgengine.cube import money_decision as money
    for w in (0.45, 0.55, 0.74, 0.85):
        cs = CubeState(match_length=15, my_away=15, opp_away=15)
        m = match_decision(P(w), cs, default_met(), 0.68)
        d = money(P(w), CubeState(), 0.68)
        assert m.take == d.take

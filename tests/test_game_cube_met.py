import numpy as np
import pytest

from bgengine.board import start_position, flip
from bgengine.cube import CubeState, money_cubeful, money_decision, CENTER, ME, OPP
from bgengine.game import Game, MatchState
from bgengine.met import MET
from bgengine.posid import to_position_id, from_position_id, to_text, from_text
from bgengine.rules import game_result


# ----------------------------------------------------------------- position id

def test_start_position_id():
    assert to_position_id(start_position()) == "4HPwATDgc/ABMA"
    assert np.array_equal(from_position_id("4HPwATDgc/ABMA"), start_position())


def test_position_id_roundtrip_random():
    from bgengine.movegen import legal_moves
    rng = np.random.default_rng(1)
    b = start_position()
    for _ in range(300):
        boards, _ = legal_moves(b, int(rng.integers(1, 7)), int(rng.integers(1, 7)))
        b = boards[rng.integers(len(boards))]
        if game_result(b):
            b = start_position()
            continue
        b = flip(b)
        for swap in (False, True):
            assert np.array_equal(from_position_id(to_position_id(b, swap), swap), b)
        assert np.array_equal(from_text(to_text(b)), b)


# ----------------------------------------------------------------------- scoring

def test_game_result_kinds():
    b = np.zeros(26, dtype=np.int8)
    b[20] = -15  # opponent still has 15, none in my home
    assert game_result(b) == 2
    b[20] = -14; b[3] = -1  # opponent checker in my home board -> backgammon
    assert game_result(b) == 3
    b = np.zeros(26, dtype=np.int8); b[0] = 1; b[20] = -14
    assert game_result(b) == 3  # on the bar -> backgammon
    b = np.zeros(26, dtype=np.int8); b[20] = -3
    assert game_result(b) == 1
    b[1] = 1
    assert game_result(b) == 0


def test_jacoby_and_cube_scoring():
    g = Game(MatchState(length=0, jacoby=True), seed=1)
    g._finish(0, 2)
    assert g.points == 1  # gammon counts single with centred cube under Jacoby
    g = Game(MatchState(length=0, jacoby=True), seed=1)
    g.dice = None
    g.double(); g.take()
    g._finish(0, 2)
    assert g.points == 4
    g = Game(MatchState(length=0, jacoby=False), seed=1)
    g._finish(1, 3)
    assert g.points == 3


def test_drop_scores_cube_value():
    g = Game(MatchState(length=0), seed=2)
    g.dice = None
    g.double(); g.take()          # cube 2 owned by the other player
    g.turn = 1 - g.turn; g.dice = None
    g.double(); g.drop()          # redouble to 4 dropped -> 2 points
    assert g.points == 2


def test_crawford_transitions():
    m = MatchState(length=5, score=[3, 0])
    g = Game(m, seed=3)
    assert not g.crawford
    g._finish(0, 1)               # 4-0: player 0 now 1-away -> next game is Crawford
    g2 = Game(m, seed=4)
    assert g2.crawford and not g2.may_double()
    g2._finish(1, 1)              # Crawford game played
    assert m.crawford_used
    g3 = Game(m, seed=5)
    assert not g3.crawford and g3.post_crawford
    g3.dice = None
    assert g3.may_double()


def test_match_win_detection():
    m = MatchState(length=3, score=[2, 2])
    g = Game(m, seed=6)
    g._finish(1, 2)
    assert m.over and m.score[1] == 4


# ---------------------------------------------------------------------- cube

def test_janowski_classic_points_no_gammons():
    # No gammons, fully live cube: take point 20%, cash point 80%
    for pw, owner, expect in [(0.2, CENTER, -1.0), (0.8, CENTER, 1.0), (0.5, CENTER, 0.0)]:
        p = np.array([pw, 0, 0, 0, 0])
        assert money_cubeful(p, owner, 1.0) == pytest.approx(expect, abs=1e-9)
    # dead cube equals cubeless equity
    p = np.array([0.6, 0.2, 0.01, 0.1, 0.0])
    assert money_cubeful(p, CENTER, 0.0) == pytest.approx(2 * 0.6 - 1 + 0.2 - 0.1 + 0.01, abs=1e-9)


def test_money_decisions_monotone():
    cs = CubeState()
    acts = []
    for pw in (0.5, 0.68, 0.72, 0.85, 0.97):
        d = money_decision(np.array([pw, 0, 0, 0, 0]), cs, 0.68)
        acts.append(d.action)
    assert acts[0] == "no double"
    assert acts[-1] in ("double/pass", "too good to double")
    assert "double/take" in acts
    # owner restrictions
    d = money_decision(np.array([0.9, 0, 0, 0, 0]), CubeState(value=2, owner=OPP), 0.68)
    assert d.action == "cannot double"


def test_too_good_with_gammons():
    p = np.array([0.95, 0.70, 0.05, 0.0, 0.0])
    d = money_decision(p, CubeState(jacoby=False), 0.68)
    assert d.action == "too good to double"


# ----------------------------------------------------------------------- MET

@pytest.fixture(scope="module")
def met():
    return MET(7)


def test_met_symmetry_and_bounds(met):
    for a in range(1, 8):
        assert met.pre[a, a] == pytest.approx(0.5, abs=1e-6)
        for b in range(1, 8):
            assert 0 < met.pre[a, b] < 1
            assert met.pre[a, b] + met.pre[b, a] == pytest.approx(1.0, abs=1e-6)


def test_met_monotone(met):
    for a in range(2, 7):
        for b in range(2, 7):
            assert met.pre[a, b] > met.pre[a + 1, b]  # needing more points is worse
            assert met.pre[a, b] < met.pre[a, b + 1]


def test_met_close_to_published_shape(met):
    # Published tables (e.g. Kazaross-XG2) put these near 60%/67%/58%; our model must be close.
    assert met.pre[2, 3] == pytest.approx(0.60, abs=0.025)
    assert met.pre[2, 4] == pytest.approx(0.67, abs=0.025)
    assert met.pre[3, 4] == pytest.approx(0.58, abs=0.025)
    assert met.pre[1, 2] == pytest.approx(0.69, abs=0.03)  # Crawford, 1-away vs 2-away

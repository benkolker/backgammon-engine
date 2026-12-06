import random

import pytest

from bgbot.board import START
from bgbot.bots import HeuristicBot, RandomBot
from bgbot.cube import CENTER, ME, OPP, cubeful_equity, decide, live_equity, take_point
from bgbot.game import play_game_cube

NO_GAMMONS = lambda p: [p, 0, 0, 0, 0]


def test_take_points_without_gammons():
    assert take_point(1, 1) == pytest.approx(0.2)            # live cube
    # dead cube (x = 0): taking at 25% is break-even against passing
    d = decide(NO_GAMMONS(0.75), CENTER, x=0.0)
    assert d.double_take == pytest.approx(1.0)


def test_live_equity_corners():
    tp, cp = 0.2, 0.8
    assert live_equity(tp, 1, 1, CENTER) == pytest.approx(-1)
    assert live_equity(cp, 1, 1, CENTER) == pytest.approx(1)
    assert live_equity(cp, 1, 1, ME) == pytest.approx(1)
    assert live_equity(tp, 1, 1, OPP) == pytest.approx(-1)


@pytest.mark.parametrize("p", [0.1, 0.3, 0.5, 0.7, 0.9])
def test_symmetry_between_sides(p):
    a = [p, 0.2 * p, 0.01, 0.2 * (1 - p), 0.01]
    b = [1 - p, 0.2 * (1 - p), 0.01, 0.2 * p, 0.01]
    assert cubeful_equity(a, CENTER) == pytest.approx(-cubeful_equity(b, CENTER))
    assert cubeful_equity(a, ME) == pytest.approx(-cubeful_equity(b, OPP))


def test_owning_the_cube_is_worth_something():
    probs = [0.6, 0.15, 0.01, 0.1, 0.005]
    assert cubeful_equity(probs, ME) > cubeful_equity(probs, CENTER) > cubeful_equity(probs, OPP)


def test_decisions_by_winning_chance():
    assert not decide(NO_GAMMONS(0.55), CENTER).should_double
    d = decide(NO_GAMMONS(0.72), CENTER)
    assert d.should_double and d.should_take
    d = decide(NO_GAMMONS(0.88), CENTER)
    assert d.should_double and not d.should_take
    # huge gammon chances: too good to double
    d = decide([0.95, 0.8, 0.1, 0.0, 0.0], CENTER)
    assert not d.should_double and d.text.startswith("Too good")


class AlwaysDouble:
    name = "always-double"

    def choose(self, pos, dice, moves):
        return 0

    def offer_double(self, pos, cube, owner):
        return True

    def accept_double(self, pos, cube, owner):
        return True


class NeverTake(AlwaysDouble):
    def accept_double(self, pos, cube, owner):
        return False


def test_pass_ends_game_at_current_cube():
    r = play_game_cube(AlwaysDouble(), NeverTake(), random.Random(1))
    assert r.passed and r.cube == 1 and abs(r.points) == 1


def test_cube_caps_and_multiplies():
    r = play_game_cube(AlwaysDouble(), AlwaysDouble(), random.Random(2), max_cube=8)
    assert r.cube <= 8 and not r.passed
    assert abs(r.points) % r.cube == 0


@pytest.mark.parametrize("seed", range(3))
def test_cubeless_bots_play_cube_games(seed):
    r = play_game_cube(RandomBot(seed), HeuristicBot(), random.Random(seed))
    assert r.cube == 1 and r.points in (-3, -2, -1, 1, 2, 3)


@pytest.mark.parametrize("seed", range(4))
def test_cube_game_uses_same_dice_as_cubeless_game(seed):
    # Bots that never double must produce exactly the cubeless game.
    from bgbot.game import play_game
    a = play_game(HeuristicBot(), RandomBot(1), random.Random(seed)).points
    b = play_game_cube(HeuristicBot(), RandomBot(1), random.Random(seed)).points
    assert a == b


class DoubleOnce(AlwaysDouble):
    """Doubles once at its first chance, then never again; always takes."""
    def __init__(self):
        self.done = False

    def choose(self, pos, dice, moves):
        return HeuristicBot().choose(pos, dice, moves)

    def offer_double(self, pos, cube, owner):
        if self.done:
            return False
        self.done = True
        return True


@pytest.mark.parametrize("seed", range(4))
def test_game_finishes_when_cube_is_owned(seed):
    r = play_game_cube(DoubleOnce(), HeuristicBot(), random.Random(seed))
    assert r.cube == 2 and not r.passed and r.plies < 400

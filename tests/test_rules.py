"""Hand-built rule tests. Positions are written as {point: count} dicts."""
import random

import pytest

from bgbot import posid
from bgbot.board import (BAR, START, apply_move, format_move, legal_moves,
                         off, parse_move, pips, result_points, swap, validate)
from bgbot.bots import HeuristicBot, RandomBot
from bgbot.game import play_game


def side(d):
    s = [0] * 25
    for p, n in d.items():
        s[24 if p == "bar" else p - 1] = n
    return tuple(s)


def moves_of(pos, dice):
    return {format_move(m) for m, _ in legal_moves(pos, dice)}


def test_start_position():
    validate(START)
    assert pips(START[0]) == 167
    assert posid.encode(START) == "4HPwATDgc/ABMA"
    assert posid.decode("4HPwATDgc/ABMA") == START


def test_opening_31_has_16_moves_and_makes_5_point():
    ms = moves_of(START, (3, 1))
    assert len(ms) == 16
    assert "8/5 6/5" in ms


def test_doubles_play_four_times():
    ms = legal_moves(START, (6, 6))
    assert all(len(m) == 4 for m, _ in ms)


def test_must_enter_from_bar_first():
    pos = (side({"bar": 1, 13: 14}), side({6: 15}))
    for m, _ in legal_moves(pos, (6, 1)):
        assert m[0][0] == 25


def test_dance_when_board_closed():
    me = side({"bar": 1, 13: 14})
    opp = side({p: 2 for p in range(1, 7)} | {13: 3})   # opponent's 1..6 = my 19..24
    pos = (me, opp)
    assert legal_moves(pos, (6, 5)) == [((), pos)]


def test_hit_sends_checker_to_bar():
    me = side({13: 15})
    opp = side({15: 1, 6: 14})       # opponent blot on their 15 = my 10
    _, after = next((m, a) for m, a in legal_moves((me, opp), (3, 1)) if (13, 10) in m)
    assert after[1][BAR] == 1 and after[1][14] == 0


def test_cannot_land_on_made_point():
    me = side({13: 15})
    opp = side({15: 2, 6: 13})       # opponent point on my 10
    assert all((13, 10) not in m for m, _ in legal_moves((me, opp), (3, 3)))


def test_must_use_both_dice_when_possible():
    # Checker on 13 with my 7 and 8 blocked: nothing can move.
    me = side({13: 1, 1: 14})
    opp = side({18: 2, 17: 2, 1: 11})          # opponent's 18, 17 = my 7, 8
    assert legal_moves((me, opp), (6, 5)) == [((), (me, opp))]
    # My 8 open: 13/8 then 8/2 is the only way to use both dice.
    opp2 = side({18: 2, 1: 13})
    assert moves_of((me, opp2), (6, 5)) == {"13/8 8/2"}


def test_must_play_larger_die_when_only_one_fits():
    # Lone checker on 8; the 14 on my 24 are blocked (my 18, 19 held).
    # 8/2 and 8/3 are each legal, but no sequence uses both dice -> play the 6.
    me = side({8: 1, 24: 14})
    opp = side({7: 2, 6: 2, 13: 11})
    assert moves_of((me, opp), (6, 5)) == {"8/2"}
    # With my 2 also held, only the 5 is playable.
    opp = side({7: 2, 6: 2, 23: 2, 13: 9})
    assert moves_of((me, opp), (6, 5)) == {"8/3"}


def test_bear_off_rules():
    me = side({5: 1, 3: 1})
    opp = side({1: 15})   # opponent far away on my 24
    # A 6 bears off the highest checker; a smaller die never bears off from a
    # lower point while a higher point is occupied.
    assert moves_of((me, opp), (6, 1)) == {"5/off 3/2", "5/4 4/off"}
    assert moves_of((me, opp), (4, 2)) == {"5/1 3/1", "5/3 3/off"}


def test_no_bear_off_with_checker_outside():
    me = side({7: 1, 2: 14})
    opp = side({1: 15})   # opponent far away on my 24
    assert moves_of((me, opp), (6, 2)) == {"7/1 2/off", "7/5 5/off"}


def test_scoring():
    win = side({})
    assert result_points(win, side({10: 13})) == 1            # 2 borne off
    assert result_points(win, side({10: 15})) == 2            # none off, none in my home
    assert result_points(win, side({20: 1, 10: 14})) == 3     # loser on their 20 = my 5
    assert result_points(win, side({"bar": 1, 10: 14})) == 3


def test_parse_and_apply_roundtrip():
    m = parse_move("24/18 13/11")
    pos = apply_move(START, m)
    assert pos[0][17] == 1 and pos[0][10] == 1


@pytest.mark.parametrize("seed", range(5))
def test_games_finish_and_conserve_checkers(seed):
    rng = random.Random(seed)
    rec = play_game(RandomBot(seed), HeuristicBot(), rng, record=True)
    assert rec.points in (-3, -2, -1, 1, 2, 3)
    pos = START
    for _seat, dice, move in rec.moves:
        legal = {a for _, a in legal_moves(pos, dice)}
        after = apply_move(pos, move)
        assert after in legal
        assert sum(after[0]) + off(after[0]) == 15
        validate(after)
        pos = swap(after)

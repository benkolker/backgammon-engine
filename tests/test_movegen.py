import numpy as np
import pytest

from bgengine.board import start_position, flip, checkers_on_board, pip_counts
from bgengine.movegen import legal_moves, move_to_str
from reference_movegen import reference_plays


def B(mine=None, opp=None, mybar=0, oppbar=0):
    """Build a position. mine/opp: {point: count}, points in the mover's numbering."""
    b = np.zeros(26, dtype=np.int8)
    for p, n in (mine or {}).items():
        b[p] = n
    for p, n in (opp or {}).items():
        b[p] = -n
    b[25] = mybar
    b[0] = oppbar
    return b


def plays(b, d1, d2):
    boards, moves = legal_moves(b, d1, d2)
    return {tuple(int(x) for x in r) for r in boards}, moves


def test_start_position_counts():
    b = start_position()
    assert checkers_on_board(b) == (15, 15)
    assert pip_counts(b) == (167, 167)
    assert np.array_equal(flip(flip(b)), b)
    assert np.array_equal(flip(b), b)  # start is symmetric


@pytest.mark.parametrize("d1", range(1, 7))
@pytest.mark.parametrize("d2", range(1, 7))
def test_all_36_rolls_from_start_match_reference(d1, d2):
    b = start_position()
    got, _ = plays(b, d1, d2)
    assert got == reference_plays(b, d1, d2)
    assert len(got) > 0


def test_known_opening_counts():
    # Opening 2-1 from the start position: 15 distinct plays (well-known count).
    got, _ = plays(start_position(), 2, 1)
    assert len(got) == 15
    # The checker count never changes in a play.
    for g in got:
        assert checkers_on_board(np.array(g, dtype=np.int8)) == (15, 15)


def test_doubles_move_four_times():
    b = B({24: 1})
    got, moves = plays(b, 1, 1)
    assert got == {tuple(B({20: 1}))}
    assert move_to_str(moves[0]) == "24/23 23/22 22/21 21/20"


def test_must_enter_from_bar_first():
    b = B({24: 2, 13: 2, 6: 11}, {}, mybar=1)
    got, moves = plays(b, 6, 6)
    # entering on 19 then three more 6s by any checkers
    for g in got:
        assert g[25] == 0
    for m in moves:
        assert m[0, 0] == 25


def test_blocked_entry_no_move():
    opp = {p: 2 for p in range(19, 25)}  # opponent closed board (my points 19-24)
    b = B({6: 14}, opp, mybar=1)
    got, moves = plays(b, 6, 5)
    assert got == {tuple(b)}
    assert move_to_str(moves[0]) == "(no move)"


def test_partial_entry_then_stuck():
    opp = {p: 2 for p in range(19, 24)}  # 24 open (die 1)
    b = B({6: 13}, opp, mybar=2)
    got, _ = plays(b, 1, 3)
    # only one checker can enter with the 1; the second can't enter; nothing else may move
    expected = B({6: 13, 24: 1}, opp, mybar=1)
    assert got == {tuple(expected)}


def test_hit_sends_to_bar():
    b = B({13: 1}, {10: 1})
    got, _ = plays(b, 3, 3)
    assert any(g[0] == 1 for g in got)  # some play hits
    hit_play = B({1: 1}, {10: 0}, oppbar=1)  # 13 -> 10* -> 7 -> 4 -> 1
    assert tuple(hit_play) in got


def test_cannot_land_on_made_point():
    b = B({8: 1}, {5: 2, 2: 2})
    got, _ = plays(b, 3, 3)
    # 8->5 blocked, so no 3 can be played at all
    assert got == {tuple(b)}


def test_must_use_both_dice_when_possible():
    # Checker on 24; opponent holds 18. 6-1: playing 6 first is blocked, 24/23 then 23/17 uses both.
    b = B({24: 1}, {18: 2})
    got, _ = plays(b, 6, 1)
    assert got == {tuple(B({17: 1}, {18: 2}))}


def test_higher_die_rule():
    # Only one die can be played; either could be, so the higher must be used.
    # Checker on 10; opponent holds 4 and 7... design: 10-6=4 ok, 10-3=7 ok, but after either, the other is blocked.
    b = B({10: 1}, {1: 2, 4: 3, 7: 2, 13: 0})
    # 10/4 blocked? 4 is held by opponent -> make 4 open and 1 blocked; 10/7 blocked by 7 -> adjust
    b = B({10: 1}, {1: 2, 7: 2})  # 6: 10/4, then 3: 4/1 blocked; 3: 10/7 blocked.
    got, _ = plays(b, 6, 3)
    assert got == {tuple(B({4: 1}, {1: 2, 7: 2}))}
    b = B({10: 1}, {1: 2, 4: 2})  # 6: 10/4 blocked; 3: 10/7 then 6: 7/1 blocked -> only the 3
    got, _ = plays(b, 6, 3)
    assert got == {tuple(B({7: 1}, {1: 2, 4: 2}))}
    # Both dice individually playable but not together, high die must be played
    b = B({10: 1}, {1: 2})
    # 10/4 then 4/1 blocked (3); 10/7 then 7/1 blocked (6): one die only -> must use 6
    got, _ = plays(b, 6, 3)
    assert got == {tuple(B({4: 1}, {1: 2}))}


def test_bearoff_exact_and_oversized():
    b = B({1: 1, 3: 1}, {20: 2})
    got, _ = plays(b, 6, 5)
    # both checkers off with oversized dice from the highest point
    assert got == {tuple(B({}, {20: 2}))}


def test_bearoff_must_take_from_highest_with_oversize():
    b = B({5: 1, 2: 1}, {20: 2})
    got, _ = plays(b, 6, 1)
    # 6 bears off the 5 (highest), the 1 moves 2/1 or (after 5 off) nothing else; or 1 first: 5/4 then 6 bears off 4, or 2/1 then 6 bears off 5
    exp = {
        tuple(B({1: 1}, {20: 2})),       # 5/off 2/1
        tuple(B({2: 1}, {20: 2})),       # 5/4 4/off -> leaves the 2
    }
    assert got == exp


def test_no_bearoff_with_checker_outside():
    b = B({7: 1, 2: 14}, {20: 2})
    got, _ = plays(b, 6, 6)
    for g in got:
        assert sum(x for x in g[1:25] if x > 0) + g[25] >= 11  # can't bear off more than 4
    assert got == reference_plays(b, 6, 6)


def test_cannot_bear_off_while_on_bar():
    b = B({1: 14}, {}, mybar=1)
    got, _ = plays(b, 1, 1)
    for g in got:
        assert g[25] == 0
    assert got == reference_plays(b, 1, 1)


def _random_game_positions(rng, n_games=60):
    out = []
    for _ in range(n_games):
        b = start_position()
        for ply in range(400):
            d1, d2 = int(rng.integers(1, 7)), int(rng.integers(1, 7))
            out.append((b.copy(), d1, d2))
            boards, _ = legal_moves(b, d1, d2)
            b = boards[rng.integers(len(boards))]
            m, o = checkers_on_board(b)
            if m == 0:
                break
            b = flip(b)
    return out


def test_random_positions_match_reference():
    rng = np.random.default_rng(12345)
    positions = _random_game_positions(rng, 40)
    assert len(positions) > 2000
    for b, d1, d2 in positions[::3]:
        got, _ = plays(b, d1, d2)
        ref = reference_plays(b, d1, d2)
        assert got == ref, (b.tolist(), d1, d2)


def test_invariants_random():
    rng = np.random.default_rng(7)
    for b, d1, d2 in _random_game_positions(rng, 30):
        boards, moves = legal_moves(b, d1, d2)
        m0, o0 = checkers_on_board(b)
        for nb, mv in zip(boards, moves):
            m1, o1 = checkers_on_board(nb)
            assert m1 <= m0 and o1 == o0  # opponent checkers only move to the bar
            # pips moved equals dice used (with bear-off wastage allowed)
            p0, _ = pip_counts(b)
            p1, _ = pip_counts(nb)
            ndice = sum(1 for k in range(4) if mv[k, 0] >= 0)
            used = sum((int(mv[k, 0]) - int(mv[k, 1])) for k in range(4) if mv[k, 0] >= 0)
            assert p0 - p1 == used
            assert ndice <= (4 if d1 == d2 else 2)
            assert np.all(nb[1:25] >= -15) and nb[25] >= 0 and nb[0] >= 0

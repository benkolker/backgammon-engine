import re

import numpy as np
import pytest

from bgengine.board import flip, start_position
from bgengine.cube import CubeState, CENTER, ME, OPP
from bgengine.gnubg import Gnubg, find_cli
from bgengine.movegen import legal_moves
from bgengine.posid import parse_position, to_position_id
from bgengine.rules import game_result
from bgengine.xgid import from_xgid, to_xgid

START = "XGID=-b----E-C---eE---c-e----B-:0:0:1:00:0:0:0:0:10"


def _positions(n):
    rng = np.random.default_rng(5)
    b, out = start_position(), []
    while len(out) < n:
        boards, _ = legal_moves(b, int(rng.integers(1, 7)), int(rng.integers(1, 7)))
        b = boards[rng.integers(len(boards))]
        b = start_position() if game_result(b) else flip(b)
        out.append(b.copy())
    return out


def test_start_position():
    p = from_xgid(START)
    assert np.array_equal(p.board, start_position()) and p.dice is None
    assert to_xgid(start_position()) == START
    assert np.array_equal(parse_position(START), start_position())


def test_roundtrip_with_cube_score_and_dice():
    states = [CubeState(), CubeState(value=4, owner=ME, jacoby=True, beavers=True),
              CubeState(value=2, owner=OPP, match_length=7, my_away=3, opp_away=5),
              CubeState(match_length=5, my_away=1, opp_away=3, crawford=True)]
    for i, b in enumerate(_positions(200)):
        cs = states[i % 4]
        p = from_xgid(to_xgid(b, cs, (6, 1)))
        assert np.array_equal(p.board, b) and p.cube == cs and p.dice == (6, 1)


def test_other_player_on_roll():
    p = from_xgid("XGID=-b----E-C---eE---c-e----B-:1:1:-1:31:2:4:0:7:10")
    assert np.array_equal(p.board, start_position()) and p.dice == (3, 1)
    assert (p.cube.value, p.cube.owner, p.cube.my_away, p.cube.opp_away) == (2, OPP, 3, 5)


@pytest.mark.parametrize("bad", ["XGID=abc", START.replace(":00:", ":70:"), START.replace("-b----E", "-z----E"),
                                 START.replace(":0:0:1:", ":0:0:2:"), "XGID=-P" + START[7:]])
def test_bad_strings_rejected(bad):
    with pytest.raises(ValueError):
        from_xgid(bad)


@pytest.mark.skipif(find_cli() is None, reason="gnubg not installed")
def test_gnubg_reads_our_xgid_the_same_way():
    boards = _positions(60)
    g = Gnubg(0)
    out = g._run([["new session", f"set xgid {to_xgid(b)}", "show board"] for b in boards])
    ids = [re.findall(r"Position ID\s*:?\s*([A-Za-z0-9+/]{14})", t) for t in out]
    assert all(ids), out[0]
    assert [i[-1] for i in ids] == [to_position_id(b) for b in boards]


def test_cli_takes_cube_and_score_from_xgid():
    import argparse

    from bgengine.cli import _apply_xgid, _cube_state
    for cs in (CubeState(value=2, owner=ME, match_length=7, my_away=3, opp_away=5),
               CubeState(value=4, owner=OPP, jacoby=True),
               CubeState(match_length=5, my_away=1, opp_away=3, crawford=True)):
        args = argparse.Namespace(pos=to_xgid(start_position(), cs, (3, 1)), cube=1, owner="center", match=0,
                                  score=None, jacoby=False, beavers=False, crawford=False, post_crawford=False,
                                  dice=None)
        _apply_xgid(args)
        assert _cube_state(args) == cs and args.dice == [3, 1]

"""Regression tests for the Stage 2 fixes and the saved-session runner."""
import json

import numpy as np
import pytest

from bgengine.board import start_position, flip
from bgengine.bot import Bot
from bgengine.cube import CubeState, money_cubeful, money_decision, CENTER, OPP
from bgengine.engine import Engine
from bgengine.game import Game, MatchState
from bgengine.movegen import legal_moves
from bgengine.posid import parse_position
from bgengine.session import Session, Resigned


@pytest.fixture(scope="module")
def engine():
    return Engine()


@pytest.fixture(scope="module")
def bot(engine):
    return Bot(engine, ply=0, cube_ply=0)


# ------------------------------------------------------------- bug 1: Jacoby
@pytest.mark.parametrize("jacoby,kind,points", [(True, 2, 1), (True, 3, 1), (False, 2, 2), (False, 3, 3)])
def test_resignation_with_centred_cube(jacoby, kind, points):
    g = Game(MatchState(jacoby=jacoby), seed=1)
    g.resign(0, kind)
    assert (g.winner, g.points) == (1, points)


def test_resignation_after_cube_turned_and_in_match():
    g = Game(MatchState(jacoby=True), seed=1)
    g.dice = None
    g.double(); g.take()
    g.resign(g.turn, 2)
    assert g.points == 4
    g = Game(MatchState(length=7), seed=1)
    g.resign(0, 2)
    assert g.points == 2 and g.match.score == [0, 2]
    with pytest.raises(ValueError):
        g.resign(0, 1)          # game already over


# ------------------------------------------------------- bug 2: match lengths
@pytest.mark.parametrize("length", [1, 7, 15, 16, 25])
def test_long_matches_play_to_the_end(tmp_path, bot, length):
    s = Session.new(str(tmp_path / "m.json"), length=length, seed=length)
    s.path = None               # speed: file writing is tested separately
    assert s.run([bot, bot])
    assert max(s.match.score) >= length and s.totals() == s.match.score


def test_match_longer_than_25_rejected():
    with pytest.raises(ValueError):
        MatchState(length=26)
    with pytest.raises(ValueError):
        CubeState(match_length=26, my_away=26, opp_away=26)
    with pytest.raises(ValueError):
        CubeState(match_length=5, my_away=0, opp_away=3)


# --------------------------------------------------------------- bug 3: dice
def test_all_36_rolls_accepted():
    for d1 in range(1, 7):
        for d2 in range(1, 7):
            g = Game(MatchState(), seed=1)
            g.dice = None
            assert g.roll((d1, d2)) == (d1, d2)


@pytest.mark.parametrize("dice", [(7, 0), (0, 1), (1, 7), (-1, 3), (2.5, 1), (True, 2)])
def test_impossible_dice_rejected(engine, dice):
    g = Game(MatchState(), seed=1)
    g.dice = None
    with pytest.raises(ValueError):
        g.roll(dice)
    assert g.dice is None
    with pytest.raises(ValueError):
        engine.analyze_move(start_position(), *dice, ply=0)


@pytest.mark.parametrize("text", [",".join(["0"] * 26), ",".join(["0", "16"] + ["0"] * 24),
                                  ",".join(["-1"] + ["1"] * 5 + ["0"] * 20)])
def test_impossible_positions_rejected(text):
    with pytest.raises(ValueError):
        parse_position(text)


# ------------------------------------------------------------ decisions
def test_jacoby_cubeful_equity():
    p = np.array([0.6, 0.3, 0.0, 0.1, 0.0])
    assert money_cubeful(p, CENTER, 0.0, True) == pytest.approx(0.2)    # dead cube: no gammons
    assert money_cubeful(p, OPP, 0.0, True) == pytest.approx(0.4)       # turned cube: gammons count
    # a centred Jacoby game cannot be too good to double
    sure = np.array([0.95, 0.7, 0.05, 0.0, 0.0])
    d = money_decision(sure, CubeState(jacoby=True), 0.68)
    assert d.nd <= 1.0 and d.double


def test_jacoby_changes_how_plays_are_scored(engine):
    b = start_position()
    plain = engine.analyze_move(b, 3, 1, ply=0, cube_state=CubeState())
    jac = engine.analyze_move(b, 3, 1, ply=0, cube_state=CubeState(jacoby=True))
    assert plain[0].equity != jac[0].equity
    assert all(-1.5 < c.equity < 1.5 for c in jac)


def test_hint_uses_the_match_score(engine, bot):
    g = Game(MatchState(length=7, score=[5, 1]), seed=3)
    expect = engine.analyze_move(g.board_for(g.turn), *g.dice, ply=0, cube_state=g.cube_state(g.turn))
    got = bot.analyze(g)
    assert [c.equity for c in got] == [c.equity for c in expect]
    assert bot.choose(g).text == got[0].text


def test_ties_broken_by_money_equity(engine):
    """At 1-away/1-away the score is the win chance alone; equal win chances are
    then ordered by money equity."""
    cs = CubeState(match_length=1, my_away=1, opp_away=1)
    cands = engine.analyze_move(start_position(), 6, 5, ply=0, cube_state=cs)
    keys = [(-round(c.equity, 4), -(2 * c.probs[0] - 1 + c.probs[1] + c.probs[2] - c.probs[3] - c.probs[4]))
            for c in cands]
    assert keys == sorted(keys)


def _race(mine, theirs):
    b = np.zeros(26, dtype=np.int8)
    for p, n in mine.items():
        b[p] = n
    for p, n in theirs.items():
        b[25 - p] = -n
    return b


def _at(board, **match):
    g = Game(MatchState(**match), seed=1)
    g.board, g.dice, g.turn = board, None, 0
    return g


def test_resigns_only_a_lost_race(bot):
    lost = _race({6: 5, 5: 5}, {1: 1})          # opponent bears off next turn
    assert bot.resigns(_at(lost, jacoby=False)) == 1
    gammoned = _race({6: 5, 5: 5, 4: 5}, {1: 1})
    assert bot.resigns(_at(gammoned, jacoby=False)) == 0     # a gammon is still at stake
    assert bot.resigns(_at(gammoned, jacoby=True)) == 1
    assert bot.resigns(_at(_race({6: 5, 5: 5}, {6: 5}), jacoby=False)) == 0
    assert bot.resigns(Game(MatchState(), seed=1)) == 0


def test_beaver_when_the_double_is_wrong(bot):
    # the doubler is far behind in a race: the right answer is beaver, if allowed
    behind = _race({6: 5, 5: 5}, {1: 4, 2: 3})
    for beavers, answer in ((True, "beaver"), (False, "take")):
        g = _at(behind, beavers=beavers)
        g.double()
        assert bot.respond(g) == answer


# ------------------------------------------------------------------ sessions
def _history(s):
    return json.loads(json.dumps(
        [[(p, k, d[0] if k == "move" else d) for p, k, d in h] for h in s.finished + [s.game.history]]))


def test_pause_and_resume_gives_the_same_match(tmp_path, bot):
    whole = Session.new(str(tmp_path / "a.json"), length=5, seed=11)
    assert whole.run([bot, bot])
    path = str(tmp_path / "b.json")
    s = Session.new(path, length=5, seed=11)
    while not s.run([bot, bot], max_steps=17):
        s = Session.load(path)          # a fresh process would do exactly this
    loaded = Session.load(path)
    assert loaded.done and loaded.match.score == whole.match.score
    assert _history(loaded) == _history(whole)


def test_money_session_with_cube_beaver_and_resign_replays(tmp_path):
    class Scripted:
        def __init__(self):
            self.turns = 0

        def resigns(self, g):
            self.turns += 1
            return 2 if self.turns == 6 else 0

        def wants_to_double(self, g):
            return g.cube_value == 1, None

        def respond(self, g):
            return "beaver" if g.may_beaver() else "take"

        def choose(self, g):
            boards, _ = g.legal()
            return type("P", (), {"board": boards[0], "text": "x"})()

    path = str(tmp_path / "money.json")
    s = Session.new(path, games=2, beavers=True, seed=5)
    assert s.run([Scripted(), Scripted()])
    loaded = Session.load(path)
    assert loaded.done and loaded.results() == s.results()
    assert any(k == "beaver" for h in loaded.finished for _, k, _ in h)


def test_damaged_or_edited_file_rejected(tmp_path, bot):
    path = str(tmp_path / "c.json")
    s = Session.new(path, length=3, seed=2)
    s.run([bot, bot], max_steps=6)
    with open(path) as f:
        data = json.load(f)
    move = next(e for e in data["games"][0] if e[1] == "move")
    move[2][1] = [int(x) for x in flip(start_position())]
    move[2][1][6], move[2][1][5] = 4, 1
    move[2][1][24] = 0
    with open(path, "w") as f:
        json.dump(data, f)
    with pytest.raises(ValueError):
        Session.load(path)
    with pytest.raises(FileExistsError):
        Session.new(path)


def test_every_runner_move_is_legal(bot):
    s = Session.new(None, length=7, seed=9)

    def check(s):
        player, kind, data = s.game.history[-1]
        if kind == "win":
            player, kind, data = s.game.history[-2]
        if kind == "move":
            text, before, after = data
            dice = [d for _, k, d in s.game.history if k == "roll"][-1]
            assert any(np.array_equal(after, x) for x in legal_moves(before, *dice)[0])

    assert s.run([bot, bot], on_step=check)


def test_resignation_offers(bot):
    contact = Game(MatchState(jacoby=False), seed=1)
    assert not bot.accepts_resignation(contact, 0, 2) and bot.accepts_resignation(contact, 0, 3)
    assert bot.accepts_resignation(Game(MatchState(jacoby=True), seed=1), 0, 1)
    assert bot.accepts_resignation(Game(MatchState(length=1), seed=1), 0, 1)     # more is useless
    assert not bot.accepts_resignation(Game(MatchState(length=5), seed=1), 0, 1)


def test_player_can_resign_during_a_turn(bot):
    class Quitter:
        def resigns(self, g):
            return 0

        def choose(self, g):
            raise Resigned(1)

    s = Session.new(None, jacoby=True, seed=3)
    assert s.run([Quitter(), Quitter()]) and s.results()[0][2] == 1


def test_save_once_per_game_still_resumes(tmp_path, bot):
    path = str(tmp_path / "fast.json")
    s = Session.new(path, length=3, seed=11)
    s.save_each_action = False
    s.run([bot, bot], max_steps=9)                  # pausing saves
    assert _history(Session.load(path)) == _history(s)
    s.run([bot, bot])
    assert Session.load(path).match.score == s.match.score

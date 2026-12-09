"""Race network routing: pure races use it, contact positions and bearoff do not."""
import numpy as np

from bgengine.arena import head_to_head
from bgengine.board import flip, is_contact, start_position
from bgengine.engine import Engine
from bgengine.nn import Net, equity

ROOT_MODEL = "models/champion.npz"


def race_position():
    b = np.zeros(26, np.int8)
    b[10], b[9], b[8] = 5, 5, 5
    b[16], b[17], b[18] = -5, -5, -5
    return b


def with_race(tmp_path):
    main = Net(hidden=16, seed=1)
    main.race = Net(hidden=8, seed=2)
    path = str(tmp_path / "m.npz")
    main.save(path)
    return main, path


def test_routing_and_roundtrip(tmp_path):
    net, path = with_race(tmp_path)
    loaded = Net.load(path)
    assert loaded.race is not None and loaded.race.hidden == 8
    race, contact = race_position(), start_position()
    assert not is_contact(race) and is_contact(contact)
    plain = Net(W1=net.W1, b1=net.b1, W2=net.W2, b2=net.b2)
    assert np.allclose(loaded.eval(race), net.race.eval(race)) and not np.allclose(loaded.eval(race), plain.eval(race))
    assert np.allclose(loaded.eval(contact), plain.eval(contact))
    assert Net.load(ROOT_MODEL).race is None


def test_search_uses_race_network(tmp_path):
    _, path = with_race(tmp_path)
    eng = Engine(path, use_bearoff=False)
    b = race_position()
    assert np.allclose(eng.evaluate(b, 0), eng.net.eval(b), atol=1e-5)
    # the incremental scoring of sibling plays must agree with scoring each play on its own
    cands = eng.analyze_move(b, 6, 4, ply=0)
    for c in cands:
        p = eng.net.eval(flip(c.board))
        assert abs(c.equity - (-equity(p))) < 1e-4


def test_arena_runs_with_race_network(tmp_path):
    net, _ = with_race(tmp_path)
    r = head_to_head(net, Net(hidden=16, seed=1), 20, seed=1)
    assert r["games"] == 40

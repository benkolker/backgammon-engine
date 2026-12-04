import numpy as np

from bgbot.board import START, legal_moves
from bgbot.net import ROLLS, Net, NetBot, SearchBot, encode, equity, flip


def test_rolls_sum_to_one():
    assert len(ROLLS) == 21 and abs(sum(w for _, w in ROLLS) - 1) < 1e-12


def test_encoding_shape_and_start_values():
    x = encode(np.array([START], dtype=np.int16))
    assert x.shape == (1, 196)
    assert x[0, -2:].tolist() == [0, 0]          # nobody has borne off


def test_flip_is_an_involution_and_negates_equity():
    o = np.array([0.6, 0.2, 0.05, 0.1, 0.01], np.float32)
    assert np.allclose(flip(flip(o)), o)
    assert np.isclose(equity(flip(o)), -equity(o))


def test_save_load_roundtrip(tmp_path):
    n = Net(16, seed=3)
    n.save(tmp_path / "n.npz")
    m = Net.load(tmp_path / "n.npz")
    assert np.allclose(n.evaluate(START), m.evaluate(START))


def test_bots_return_legal_index():
    n = Net(16)
    ms = legal_moves(START, (6, 4))
    for bot in (NetBot(n), SearchBot(n, keep=3)):
        assert 0 <= bot.choose(START, (6, 4), ms) < len(ms)


def test_training_step_moves_output_toward_target():
    n = Net(16, seed=1)
    x = encode(np.array([START], dtype=np.int16))[0]
    t = np.array([1, 0, 0, 0, 0], np.float32)
    before = n.forward(x[None])[0, 0]
    for _ in range(20):
        n.train_step(x, t, 0.1)
    assert n.forward(x[None])[0, 0] > before

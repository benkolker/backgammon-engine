"""Hand-made contact features (inputs 200..233) and networks that use them."""
import numpy as np

from bgengine.board import flip, start_position
from bgengine.encoding import NEXTRA, NFEAT, encode_dense_n
from bgengine.engine import Engine
from bgengine.nn import Net, equity


def extra(b):
    return encode_dense_n(b, NFEAT + NEXTRA)[NFEAT:]


def test_base_encoding_unchanged_and_symmetric_start():
    b = start_position()
    assert np.allclose(encode_dense_n(b, NFEAT), encode_dense_n(b, NFEAT + NEXTRA)[:NFEAT])
    x = extra(b)
    assert np.allclose(x, extra(flip(b)))      # the start is the same for both sides
    assert x[0] == 1.0 and x[6] == 1 / 6 and x[16] == 0 and x[18] == 0


def test_shots_at_a_blot():
    b = np.zeros(26, np.int8)
    b[7] = 1; b[10] = 2; b[20] = 3        # mine
    b[3] = -2; b[18] = -3                 # opponent's, 4 pips behind my blot
    x = extra(b)
    assert x[16] == 1 / 5                 # one blot of mine
    assert round(float(x[18]) * 36) == 11  # any 4, direct
    assert round(float(x[19]) * 36) == 4   # 3-1 twice, 2-2, 1-1
    assert x[20] == 0 and x[21] == 0       # the opponent has no blot


def test_blocked_combination_shot_is_not_counted():
    b = np.zeros(26, np.int8)
    b[8] = 1; b[20] = 2; b[2] = -1
    b[4] = 2; b[6] = 2                    # my points block 6 = 4+2 (via 6 or 4) and 3+3, 2x3
    open_x = extra(np.where(np.arange(26) == 4, 0, np.where(np.arange(26) == 6, 0, b)).astype(np.int8))
    blocked = extra(b)
    assert blocked[19] < open_x[19]


def test_widened_network_starts_identical_and_search_agrees():
    f = Net(hidden=12, seed=7)
    wide = Net(W1=np.vstack([f.W1, np.zeros((NEXTRA, 12), np.float32)]), b1=f.b1, W2=f.W2, b2=f.b2)
    rng = np.random.default_rng(0)
    boards = np.stack([start_position(), flip(start_position())])
    assert np.allclose(f.eval(boards), wide.eval(boards))
    wide.W1[NFEAT:] = rng.standard_normal((NEXTRA, 12)).astype(np.float32)
    path = None
    import tempfile, os
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "w.npz")
        wide.save(path)
        eng = Engine(path, use_bearoff=False)
    assert not np.allclose(f.eval(boards[0]), eng.net.eval(boards[0]))
    # incremental scoring of sibling plays equals scoring each play separately
    for c in eng.analyze_move(start_position(), 6, 3, ply=0):
        assert abs(c.equity + equity(eng.net.eval(flip(c.board)))) < 1e-4

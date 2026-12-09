"""Distillation: the hand-written gradient, and the teacher label layout."""
import os

import numpy as np
import pytest

from bgengine.nn import Net, equity
from tools.distill import bce, forward, numpy_grads

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_gradient_matches_finite_differences():
    rng = np.random.default_rng(0)
    p = {k: getattr(Net(hidden=6, seed=3), k).astype(np.float64) for k in ("W1", "b1", "W2", "b2")}
    x = (rng.random((8, 200)) < 0.2).astype(np.float64)
    t = rng.random((8, 5))
    w = np.ones(8)
    g = numpy_grads(p, x, t, w)
    for key in p:
        i = tuple(int(rng.integers(0, s)) for s in p[key].shape)
        q = {k: v.copy() for k, v in p.items()}
        q[key][i] += 1e-6
        hi = bce(forward(q, x)[1], t, w)
        q[key][i] -= 2e-6
        lo = bce(forward(q, x)[1], t, w)
        # bce averages over the 5 outputs too; the gradient does not
        assert abs(g[key][i] - (hi - lo) / 2e-6 * 5) < 1e-5


def test_sage_labels_match_the_nets_perspective_and_column_order():
    """Round 1 post-mortem: labels are (win, win g, win bg, lose g, lose bg) for the side
    on roll, cumulative, cubeless, exactly what the champion outputs."""
    bgsage = pytest.importorskip("bgsage")
    path = os.path.join(ROOT, "data", "expert", "sage1", "val.npz")
    if not os.path.exists(path):
        pytest.skip("dataset not present")
    z = np.load(path)
    boards, stored = z["board"][:200], z["probs"][:200]
    res = bgsage.batch_evaluate(
        [{"board": b.tolist(), "cube_value": 1, "cube_owner": "centered", "away1": 0, "away2": 0,
          "is_crawford": False} for b in boards], eval_level="1ply", jacoby=False, beaver=False)
    fresh = np.array([[r.probs.win, r.probs.gammon_win, r.probs.backgammon_win, r.probs.gammon_loss,
                       r.probs.backgammon_loss] for r in res])
    assert np.abs(fresh - stored).max() < 1e-6
    # equity from the stored columns equals the teacher's own cubeless equity: cumulative columns
    assert max(abs(equity(p.astype(np.float64)) - r.cubeless_equity) for p, r in zip(stored, res)) < 0.01
    mine = Net.load(os.path.join(ROOT, "models", "champion.npz")).eval(boards)
    assert all(np.corrcoef(mine[:, c], stored[:, c])[0, 1] > 0.7 for c in range(5))
    assert np.corrcoef(mine[:, 0], stored[:, 0])[0, 1] > 0.99

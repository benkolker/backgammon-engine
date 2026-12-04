"""Widen a trained network (Net2Net-style) without changing its function.

New hidden units get small random input weights and zero output weights, so
the widened network computes exactly the same outputs; training then grows
the new capacity.

    python tools/widen.py models/td_h128/champion.npz 256 models/widened_h256_init.npz
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from bgengine.nn import Net  # noqa: E402


def widen(net, hidden, seed=0):
    rng = np.random.default_rng(seed)
    h0 = net.hidden
    assert hidden > h0
    I = net.W1.shape[0]
    W1 = np.concatenate([net.W1, (rng.standard_normal((I, hidden - h0)) * 0.1).astype(np.float32)], axis=1)
    b1 = np.concatenate([net.b1, np.zeros(hidden - h0, dtype=np.float32)])
    W2 = np.concatenate([net.W2, np.zeros((net.W2.shape[0], hidden - h0), dtype=np.float32)], axis=1)
    out = Net(W1=np.ascontiguousarray(W1), b1=b1, W2=np.ascontiguousarray(W2), b2=net.b2.copy(),
              meta={"widened_from": net.meta.get("games"), "hidden": hidden})
    return out


if __name__ == "__main__":
    src, h, dst = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    n = Net.load(src)
    w = widen(n, h)
    from bgengine.board import start_position
    assert np.allclose(n.eval(start_position()), w.eval(start_position()), atol=1e-5)
    w.save(dst)
    print("wrote", dst)

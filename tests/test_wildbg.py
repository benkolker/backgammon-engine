"""Real integration test of the wildbg teacher (skipped without data/onnxruntime)."""
import numpy as np
import pytest

from bgengine.board import is_contact
from bgengine.wildbg import Wildbg, data_dir, load_rollouts

pytest.importorskip("onnxruntime")
pytestmark = pytest.mark.skipif(data_dir() is None, reason="wildbg data not downloaded")


def eq(p):
    return 2 * p[:, 0] - 1 + p[:, 1] - p[:, 3] + p[:, 2] - p[:, 4]


@pytest.mark.parametrize("name,contact", [("0021/contact.csv", True), ("0022/race.csv", False)])
def test_nets_reproduce_their_rollout_labels(name, contact):
    b, p, _ = load_rollouts(files=(name,))
    keep = np.array([is_contact(x) == contact for x in b[:3000]])
    b, p = b[:3000][keep][:500], p[:3000][keep][:500]
    out = Wildbg().evaluate(b)
    assert np.abs(eq(out) - eq(p)).mean() < 0.05
    on_bar = (b[:, 0] > 0) | (b[:, 25] > 0)
    if on_bar.sum() > 30:  # guards the sign convention of the opponent's bar
        assert np.abs(eq(out) - eq(p))[on_bar].mean() < 0.09

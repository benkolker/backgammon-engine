import os
import sys

import numpy as np
import pytest

from bgengine import expert
from bgengine.nn import Net

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import distill  # noqa: E402


class FakeTeacher:
    name = level = "fake"

    def evaluate(self, q):
        return [([0.5, 0.1, 0.0, 0.1, 0.0], 0.0, -0.5, 1.0, False, True)] * len(q)

    def rank(self, b, d1, d2):
        from bgengine.movegen import legal_moves
        boards, _ = legal_moves(b, d1, d2)
        return [(x, [0.5, 0.1, 0.0, 0.1, 0.0], 0.0) for x in boards]


class FakeEngine:
    model_path = "fake.npz"
    net = Net(hidden=8)

    def analyze_move(self, b, d1, d2, ply=0):
        from bgengine.movegen import legal_moves
        boards, _ = legal_moves(b, d1, d2)
        return [type("C", (), {"board": x}) for x in boards]


@pytest.fixture(scope="module")
def data():
    return expert.build(FakeTeacher(), FakeEngine(), 400, seed=1, move_fraction=0.2, log=lambda *_: None)


def test_dataset_is_valid_and_split_by_game(data):
    assert expert.validate(data) == []
    parts = expert.split(data, val=0.25, test=0.25)
    assert sum(len(p["board"]) for p in parts.values()) == len(data["board"])
    games = [set(p["game"].tolist()) for p in parts.values()]
    assert not (games[0] & games[1] or games[0] & games[2] or games[1] & games[2])
    for p in parts.values():
        assert ((p["cand_row"] >= 0) & (p["cand_row"] < len(p["board"]))).all()


def test_validate_catches_bad_labels(data):
    broken = dict(data)
    broken["probs"] = data["probs"].copy()
    broken["probs"][0] = [0.2, 0.9, 0.0, 0.0, 0.0]
    assert expert.validate(broken)


def test_trainer_forward_matches_engine(data):
    from bgengine.encoding import encode_dense
    net = Net(hidden=16, seed=3)
    x = np.stack([encode_dense(b) for b in data["board"][:50]])
    y = distill.forward({k: getattr(net, k) for k in distill.KEYS}, x)[1]
    raw = net.eval(data["board"][:50])  # engine output after consistency clamping
    assert np.allclose(raw[:, 0], y[:, 0], atol=1e-5)


def test_numpy_gradient():
    rng = np.random.default_rng(0)
    p = {"W1": rng.normal(size=(6, 4)), "b1": rng.normal(size=4), "W2": rng.normal(size=(5, 4)), "b2": rng.normal(size=5)}
    x, t, w = rng.random((7, 6)), rng.random((7, 5)), np.ones(7)
    g = distill.numpy_grads(p, x, t, w)
    for k in distill.KEYS:
        i = (0,) * p[k].ndim
        old = p[k][i]
        vals = []
        for eps in (1e-5, -1e-5):
            p[k][i] = old + eps
            vals.append(distill.bce(distill.forward(p, x)[1], t, w) * 5)  # bce averages the 5 outputs
        p[k][i] = old
        assert g[k][i] == pytest.approx((vals[0] - vals[1]) / 2e-5, rel=1e-4)

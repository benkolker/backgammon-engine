"""Neural-network evaluator and TD self-play training (numpy, no other deps).

The network sees a position from the side on roll (before the roll) and
outputs five probabilities for that side:

    [win, win gammon, win backgammon, lose gammon, lose backgammon]

(win gammon includes win backgammon, as in gnubg). Cubeless equity is
``2*win - 1 + wg - lg + wbg - lbg``.

Inputs follow Tesauro's encoding: per side and point, units for >=1, >=2,
>=3 checkers and (n-3)/2 above three; plus bar/2 and borne-off/15 per side
(196 inputs). Training is TD(0) on pre-roll positions: the target for a
position is the flipped evaluation of the position the opponent faces after
the chosen move, or the exact result at the end of the game.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np

from .board import START, legal_moves, result_points, swap

N_INPUTS = 196


def encode(sides: np.ndarray) -> np.ndarray:
    """``sides``: int array (k, 2, 25) of (me, opp). Returns (k, 196) float32."""
    k = sides.shape[0]
    pts = sides[:, :, :24].astype(np.float32)
    feats = np.stack([pts >= 1, pts >= 2, pts >= 3, np.maximum(pts - 3, 0) / 2], -1)
    x = feats.reshape(k, 2 * 24 * 4).astype(np.float32)
    bar = sides[:, :, 24].astype(np.float32) / 2
    off = (15 - sides.sum(2)).astype(np.float32) / 15
    return np.concatenate([x, bar, off], 1)


def equity(out: np.ndarray) -> np.ndarray:
    return 2 * out[..., 0] - 1 + out[..., 1] - out[..., 3] + out[..., 2] - out[..., 4]


def flip(out: np.ndarray) -> np.ndarray:
    """Probabilities for the other side."""
    return np.array([1 - out[0], out[3], out[4], out[1], out[2]], dtype=np.float32)


def _sig(z):
    return 1.0 / (1.0 + np.exp(-z))


class Net:
    def __init__(self, hidden: int = 80, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.hidden = hidden
        self.W1 = (rng.standard_normal((N_INPUTS, hidden)) * 0.1).astype(np.float32)
        self.b1 = np.zeros(hidden, np.float32)
        self.W2 = (rng.standard_normal((hidden, 5)) * 0.1).astype(np.float32)
        self.b2 = np.zeros(5, np.float32)
        self.games_trained = 0

    def forward(self, x: np.ndarray) -> np.ndarray:
        return _sig(_sig(x @ self.W1 + self.b1) @ self.W2 + self.b2)

    def train_step(self, x: np.ndarray, target: np.ndarray, lr: float) -> None:
        """One gradient step on a single example (cross-entropy on each output)."""
        h = _sig(x @ self.W1 + self.b1)
        out = _sig(h @ self.W2 + self.b2)
        g2 = out - target                       # d loss / d logits
        gh = (self.W2 @ g2) * h * (1 - h)
        self.W2 -= lr * np.outer(h, g2)
        self.b2 -= lr * g2
        self.W1 -= lr * np.outer(x, gh)
        self.b1 -= lr * gh

    def train_batch(self, X: np.ndarray, Y: np.ndarray, lr: float) -> float:
        """One minibatch step (mean cross-entropy). Returns the batch loss."""
        h = _sig(X @ self.W1 + self.b1)
        out = _sig(h @ self.W2 + self.b2)
        n = len(X)
        g2 = (out - Y) / n
        gh = (g2 @ self.W2.T) * h * (1 - h)
        self.W2 -= lr * h.T @ g2
        self.b2 -= lr * g2.sum(0)
        self.W1 -= lr * X.T @ gh
        self.b1 -= lr * gh.sum(0)
        o = np.clip(out, 1e-6, 1 - 1e-6)
        return float(-(Y * np.log(o) + (1 - Y) * np.log(1 - o)).mean())

    def evaluate(self, pos) -> np.ndarray:
        return self.forward(encode(np.array([pos], dtype=np.int16)))[0]

    def save(self, path: str | Path, meta: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2,
                 meta=json.dumps((meta or {}) | {"hidden": self.hidden,
                                                  "games_trained": self.games_trained}))

    @classmethod
    def load(cls, path: str | Path) -> "Net":
        d = np.load(path)
        meta = json.loads(str(d["meta"]))
        net = cls(meta["hidden"])
        net.W1, net.b1, net.W2, net.b2 = d["W1"], d["b1"], d["W2"], d["b2"]
        net.games_trained = meta.get("games_trained", 0)
        return net


def rank_moves(net: Net, moves) -> tuple[np.ndarray, np.ndarray]:
    """0-ply: return (my equity per move, opponent-view outputs per move)."""
    arr = np.array([swap(a) for _, a in moves], dtype=np.int16)
    outs = net.forward(encode(arr))
    return -equity(outs), outs


class CubeMixin:
    """Cube decisions from the net's cubeless probabilities via Janowski."""

    def _decision(self, pos, owner):
        from .bots import is_contact
        from .cube import decide, efficiency

        return decide(self.net.evaluate(pos), owner, efficiency(not is_contact(pos)))

    def offer_double(self, pos, cube, owner) -> bool:
        return self._decision(pos, owner).should_double

    def accept_double(self, pos, cube, owner) -> bool:
        return self._decision(pos, owner).should_take


class NetBot(CubeMixin):
    def __init__(self, net: Net, name: str = "net") -> None:
        self.net, self.name = net, name

    def choose(self, pos, dice, moves) -> int:
        # A move that ends the game is always best.
        for i, (_, a) in enumerate(moves):
            if sum(a[0]) == 0:
                return i
        eq, _ = rank_moves(self.net, moves)
        return int(np.argmax(eq))


def train(net: Net, games: int, lr: float, seed: int, log_every: int = 1000,
          checkpoint: str | None = None, log=print) -> None:
    rng = random.Random(seed)
    t0 = time.time()
    for g in range(games):
        pos = START
        while True:
            dice = (rng.randint(1, 6), rng.randint(1, 6))
            if dice[0] == dice[1] and pos == START:
                continue                      # no doubles on the opening roll
            moves = legal_moves(pos, dice)
            x = encode(np.array([pos], dtype=np.int16))[0]
            finish = next((m for m in moves if sum(m[1][0]) == 0), None)
            if finish is not None:
                after = finish[1]
                pts = result_points(after[0], after[1])
                target = np.array([1, pts >= 2, pts >= 3, 0, 0], np.float32)
                net.train_step(x, target, lr)
                break
            eq, outs = rank_moves(net, moves)
            i = int(np.argmax(eq))
            net.train_step(x, flip(outs[i]), lr)
            pos = swap(moves[i][1])
        net.games_trained += 1
        if log_every and (g + 1) % log_every == 0:
            log(f"games {net.games_trained}  {(g + 1) / (time.time() - t0):.1f} games/s")
            if checkpoint:
                net.save(checkpoint, {"lr": lr, "seed": seed})


ROLLS = [((a, b), (1 if a == b else 2) / 36) for a in range(1, 7) for b in range(1, a + 1)]


def one_ply_equity(net: Net, after) -> float:
    """My equity for ``after`` (my move done, opponent to roll), averaging the
    opponent's 21 rolls, each answered by the opponent's best 0-ply move."""
    opp_pos = swap(after)
    total = 0.0
    for dice, w in ROLLS:
        moves = legal_moves(opp_pos, dice)
        if any(sum(a[0]) == 0 for _, a in moves):
            opp_after = next(a for _, a in moves if sum(a[0]) == 0)
            total -= w * result_points(opp_after[0], opp_after[1])
            continue
        eq_opp, outs = rank_moves(net, moves)
        i = int(np.argmax(eq_opp))
        # outs[i] is from my side (I'm on roll after the opponent's reply).
        total += w * float(equity(outs[i]))
    return total


class SearchBot(CubeMixin):
    """1-ply search: rank all moves at 0-ply, keep the best ``keep`` within
    ``window`` equity, and re-rank those by :func:`one_ply_equity`."""

    def __init__(self, net: Net, keep: int = 8, window: float = 0.16, name: str = "net-1ply"):
        self.net, self.keep, self.window, self.name = net, keep, window, name

    def choose(self, pos, dice, moves) -> int:
        for i, (_, a) in enumerate(moves):
            if sum(a[0]) == 0:
                return i
        eq, _ = rank_moves(self.net, moves)
        order = np.argsort(-eq)
        cands = [int(i) for i in order[: self.keep] if eq[i] >= eq[order[0]] - self.window]
        if len(cands) == 1:
            return cands[0]
        scores = [one_ply_equity(self.net, moves[i][1]) for i in cands]
        return cands[int(np.argmax(scores))]

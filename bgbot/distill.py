"""Supervised training from GNU Backgammon's evaluations ("distillation").

Positions come from games between gnubg 0-ply bots with 10% random moves for
variety. Each pre-roll position is labelled with gnubg's 0-ply cubeless
probabilities for the side on roll. The net then learns those probabilities by
minibatch cross-entropy. This calibrates winning and gammon chances, which the
cube decisions depend on; TD self-play can continue from the result.

gnubg is used only as a label source, through its separately installed
Python package; no gnubg code is copied.
"""
from __future__ import annotations

import os
import random
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .board import START, legal_moves, swap
from .net import Net, encode


def _gen(args) -> tuple[np.ndarray, np.ndarray]:
    n, seed, eps, plies = args
    import gnubg

    from .bots import GnubgBot

    rng = random.Random(seed)
    bot = GnubgBot(0)
    ec = gnubg.eval_context(0, plies, 1, 1 if plies else 0, 0)
    ci = gnubg.cube_info()
    pos_list, labels = [], []
    while len(pos_list) < n:
        pos = START
        while sum(pos[0]) and sum(pos[1]) and len(pos_list) < n:
            pos_list.append(pos)
            labels.append(gnubg.evaluate((pos[1], pos[0]), ci, ec)[:5])
            d = (rng.randint(1, 6), rng.randint(1, 6))
            ms = legal_moves(pos, d)
            if len(ms) == 1:
                i = 0
            elif rng.random() < eps:
                i = rng.randrange(len(ms))
            else:
                i = bot.choose(pos, d, ms)
            after = ms[i][1]
            if not sum(after[0]):
                break
            pos = swap(after)
    X = encode(np.array(pos_list, dtype=np.int16))
    return X, np.array(labels, dtype=np.float32)


def make_dataset(n: int, seed: int = 1, eps: float = 0.1, workers: int | None = None,
                 plies: int = 0, chunk_dir: str | None = None, chunk: int = 50_000, log=print):
    """Generate ``n`` labelled positions. With ``chunk_dir``, work is saved in
    chunks of ``chunk`` positions and existing chunks are reused (resumable)."""
    from pathlib import Path

    workers = workers or os.cpu_count() or 1
    chunk = min(chunk, n)
    Xs, Ys = [], []
    n_chunks = -(-n // chunk)
    with ProcessPoolExecutor(workers) as ex:
        for c in range(n_chunks):
            path = Path(chunk_dir) / f"p{plies}_s{seed}_c{c:04d}.npz" if chunk_dir else None
            if path and path.exists():
                z = np.load(path); Xs.append(z["X"]); Ys.append(z["Y"]); continue
            t = time.time()
            per = -(-chunk // workers)
            parts = list(ex.map(_gen, [(per, seed * 100_000 + c * 100 + w, eps, plies)
                                       for w in range(workers)]))
            X = np.concatenate([p[0] for p in parts])[:chunk].astype(np.float16)
            Y = np.concatenate([p[1] for p in parts])[:chunk]
            if path:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(path, X=X, Y=Y)
            Xs.append(X); Ys.append(Y)
            log(f"chunk {c + 1}/{n_chunks}: {len(X)} positions, {plies}-ply labels, "
                f"{len(X) / (time.time() - t):.0f}/s")
    return np.concatenate(Xs)[:n], np.concatenate(Ys)[:n]


def fit(net: Net, X, Y, epochs: int = 10, lr: float = 0.5, batch: int = 128,
        Xval=None, Yval=None, log=print) -> None:
    rng = np.random.default_rng(0)
    for ep in range(epochs):
        t0 = time.time()
        idx = rng.permutation(len(X))
        lr_ep = lr * (1 - ep / epochs) + 0.05 * lr * ep / epochs
        losses = [net.train_batch(X[idx[i:i + batch]], Y[idx[i:i + batch]], lr_ep)
                  for i in range(0, len(X), batch)]
        msg = f"epoch {ep + 1}/{epochs} lr {lr_ep:.3f} train loss {np.mean(losses):.4f}"
        if Xval is not None:
            out = net.forward(Xval)
            msg += f"  val |P(win) error| {np.abs(out[:, 0] - Yval[:, 0]).mean():.4f}"
        log(msg + f"  ({time.time() - t0:.0f}s)")

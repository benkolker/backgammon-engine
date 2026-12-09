"""Pure-race training positions (no contact, outside the bearoff tables), labelled by Open Sage.

    python tools/race_data.py --out data/expert/race --train 400000 --val 20000

Half the positions come from the champion's own games (every race position of each game,
plus the afterstates of other plays); half are random races, so that long and short races,
lopsided pip counts and gammon-prone races are all covered. Positions are then balanced over
average-pip bins. Held-out checker-error positions (data/fresh_*.pkl) and anything in the
validation set are never used for training.
"""
import argparse
import glob
import json
import os
import pickle
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import numpy as np  # noqa: E402

from bgengine.bearoff import is_bearoff  # noqa: E402
from bgengine.board import flip, is_contact, pip_counts, start_position  # noqa: E402
from bgengine.engine import Engine  # noqa: E402
from bgengine.rules import game_result  # noqa: E402

BINS = [0, 30, 50, 70, 90, 110, 140, 180, 400]


def is_race(b):
    return (not is_contact(b)) and (not is_bearoff(b)) and b[25] == 0 and b[0] == 0


def played(engine, games, seed, explore=0.15):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(games):
        b, racing = start_position(), 0
        for _ in range(400):
            d1, d2 = int(rng.integers(1, 7)), int(rng.integers(1, 7))
            cands = engine.analyze_move(b, d1, d2, ply=0)
            if not is_contact(b):
                racing += 1
                if is_race(b):
                    out.append(b.copy())
                for c in cands[1:4]:
                    if not game_result(c.board) and rng.random() < 0.5 and is_race(flip(c.board)):
                        out.append(flip(c.board))
            pick = int(rng.integers(1, min(4, len(cands)))) if len(cands) > 1 and rng.random() < explore else 0
            if game_result(cands[pick].board):
                break
            b = flip(cands[pick].board)
            if racing > 3 and is_bearoff(b):
                break
    return out


def random_races(n, seed):
    """Mine on points 1..t, the opponent's on t+1..24 (so no contact). Checkers
    off, spread and total are random; low points are favoured, as in real races."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        t = int(rng.integers(3, 22))
        b = np.zeros(26, np.int8)
        for sign, lo, hi in ((1, 1, t), (-1, t + 1, 24)):
            left = 15 - (int(rng.integers(0, 10)) if rng.random() < 0.4 else 0)
            w = rng.random(hi - lo + 1) ** 2 + 0.02
            pts = rng.choice(np.arange(lo, hi + 1), size=left, p=w / w.sum())
            for p in pts:
                b[p] += sign
        # distance of the opponent's checkers is measured from their side
        if is_race(b):
            out.append(b)
    return out


def balance(boards, n, rng):
    pips = np.array([sum(pip_counts(b)) / 2 for b in boards])
    which = np.digitize(pips, BINS) - 1
    idx = []
    per = n // (len(BINS) - 1)
    for k in range(len(BINS) - 1):
        ids = np.flatnonzero(which == k)
        idx += list(rng.choice(ids, min(len(ids), per), replace=False)) if len(ids) else []
    rest = np.setdiff1d(np.arange(len(boards)), idx)
    idx += list(rng.choice(rest, min(len(rest), n - len(idx)), replace=False))
    return [boards[i] for i in idx], np.bincount(which, minlength=len(BINS) - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "expert", "race"))
    ap.add_argument("--train", type=int, default=400000)
    ap.add_argument("--val", type=int, default=20000)
    ap.add_argument("--games", type=int, default=8000, help="self-play games for the training half")
    ap.add_argument("--level", default="3ply")
    ap.add_argument("--seed", type=int, default=777)
    args = ap.parse_args()
    from deep_labels import label, save
    eng = Engine()
    banned = set()
    for f in glob.glob(os.path.join(ROOT, "data", "fresh_*.pkl")):
        with open(f, "rb") as fh:       # our own files
            banned.update(row[0].tobytes() for row in pickle.load(fh))
    os.makedirs(args.out, exist_ok=True)
    val_keys = set()
    for name, n, seed in (("val", args.val, args.seed + 1), ("train", args.train, args.seed)):
        done = os.path.join(args.out, name + ".npz")
        if name == "val" and os.path.exists(done):
            val_keys = {b.tobytes() for b in np.load(done)["board"]}
            continue
        pool, seen = [], set(banned) | val_keys
        games = max(200, n // 8) if name == "val" else args.games
        raw = played(eng, games, seed) + random_races(n, seed + 5)
        rng = np.random.default_rng(seed)
        for b in raw:
            k = b.tobytes()
            if k not in seen:
                seen.add(k)
                pool.append(b)
        boards, bins = balance(pool, n, rng)
        print(f"{name}: {len(raw)} raw, {len(pool)} unique, {len(boards)} kept; pip bins {bins.tolist()}", flush=True)
        if name == "val":
            val_keys = {b.tobytes() for b in boards}
        arr = np.array(boards, np.int8)
        probs = label(arr, args.level, os.path.join(args.out, "parts"), name)
        save(os.path.join(args.out, name + ".npz"), arr, probs, args.level)
    print("done", flush=True)


if __name__ == "__main__":
    main()

"""Deeper teacher labels, plus extra positions from the champion's weak areas.

    python tools/deep_labels.py --base data/expert/sage1 --out data/expert/deep3 --extra 300000

Writes <out>/train.npz and val.npz (base positions relabelled) and
<out>_weak/train.npz (relabelled base + weak-area positions), val.npz.
Resumable: finished label chunks are kept as part files. Positions of the
held-out sets data/fresh_*.pkl are never added.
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

from bgengine.board import flip, start_position  # noqa: E402
from bgengine.engine import Engine  # noqa: E402
from bgengine.rules import game_result  # noqa: E402
from error_by_type import kind  # noqa: E402

WEAK = {"all escaped, still contact", "back game (2+ anchors)", "attacking (opponent on bar)"}


def weak_positions(n, seed):
    """Positions the network scores when choosing a play in a weak-area
    position: the opponent's view after several of the better candidates."""
    eng = Engine()
    rng = np.random.default_rng(seed)
    seen = set()
    for f in glob.glob(os.path.join(ROOT, "data", "fresh_*.pkl")):
        with open(f, "rb") as fh:       # our own files
            seen.update(row[0].tobytes() for row in pickle.load(fh))
    banned = len(seen)
    out, b = [], start_position()
    while len(out) < n:
        d1, d2 = int(rng.integers(1, 7)), int(rng.integers(1, 7))
        cands = eng.analyze_move(b, d1, d2, ply=0)
        if kind(b) in WEAK and len(cands) > 1:
            top = cands[:6]
            for i in rng.choice(len(top), size=min(3, len(top)), replace=False):
                a = top[i].board
                if not game_result(a):
                    x = flip(a)
                    if x.tobytes() not in seen:
                        seen.add(x.tobytes())
                        out.append(x)
        pick = int(rng.integers(1, min(4, len(cands)))) if len(cands) > 1 and rng.random() < 0.15 else 0
        nb = cands[pick].board
        b = start_position() if game_result(nb) else flip(nb)
    print(f"{n} weak-area positions ({banned} held-out positions excluded)", flush=True)
    return np.array(out[:n], np.int8)


def label(boards, level, folder, tag, chunk=20000):
    import bgsage
    os.makedirs(folder, exist_ok=True)
    parts = []
    for k, s in enumerate(range(0, len(boards), chunk)):
        path = os.path.join(folder, f"part_{tag}_{k:04d}.npy")
        if not os.path.exists(path):
            q = [{"board": b.tolist(), "cube_value": 1, "cube_owner": "centered", "away1": 0, "away2": 0,
                  "is_crawford": False} for b in boards[s:s + chunk]]
            res = bgsage.batch_evaluate(q, eval_level=level, jacoby=False, beaver=False)
            p = np.array([[r.probs.win, r.probs.gammon_win, r.probs.backgammon_win, r.probs.gammon_loss,
                           r.probs.backgammon_loss] for r in res], np.float32)
            np.save(path + ".tmp.npy", p)
            os.replace(path + ".tmp.npy", path)
            print(f"{tag}: {min(s + chunk, len(boards))}/{len(boards)}", flush=True)
        parts.append(np.load(path))
    return np.concatenate(parts)


def save(path, boards, probs, level):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    meta = np.array(json.dumps({"teacher": "bgsage", "level": level}))
    np.savez_compressed(path, board=boards, probs=probs, meta=meta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(ROOT, "data", "expert", "sage1"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "expert", "deep3"))
    ap.add_argument("--extra", type=int, default=300000)
    ap.add_argument("--level", default="3ply")
    ap.add_argument("--seed", type=int, default=555)
    args = ap.parse_args()
    parts = os.path.join(args.out, "parts")
    split = {}
    for name in ("train", "val"):
        boards = np.load(os.path.join(args.base, name + ".npz"))["board"]
        split[name] = (boards, label(boards, args.level, parts, name))
        save(os.path.join(args.out, name + ".npz"), *split[name], args.level)
        save(os.path.join(args.out + "_weak", name + ".npz"), *split[name], args.level)
    if args.extra:
        extra = weak_positions(args.extra, args.seed)
        probs = label(extra, args.level, parts, "weak")
        boards, base = split["train"]
        save(os.path.join(args.out + "_weak", "train.npz"), np.concatenate([boards, extra]),
             np.concatenate([base, probs]), args.level)
    print("done", flush=True)


if __name__ == "__main__":
    main()

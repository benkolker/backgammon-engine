"""Checker error on positions that appear in NO training file, judged by gnubg 2-ply.

    python tools/fresh_error.py --n 4000 --seed 9100 --ply 0 name=PATH name=PATH ...

Positions come from gnubg-independent play (Open Sage static, new seed) and any
position found in data/expert/*/train.npz is rejected. All models see the same
positions; differences are also reported pairwise against the first model.
"""
import argparse
import glob
import json
import math
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from bgengine.board import flip, start_position  # noqa: E402
from bgengine.engine import Engine  # noqa: E402
from bgengine.gnubg import Gnubg  # noqa: E402
from bgengine.movegen import legal_moves  # noqa: E402
from bgengine.rules import game_result  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def testset(n, seed):
    path = os.path.join(ROOT, "data", f"fresh_{n}_{seed}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:  # our own file
            return pickle.load(f)
    import bgsage
    seen = set()
    for f in glob.glob(os.path.join(ROOT, "data", "expert", "**", "train.npz"), recursive=True):
        seen.update(b.tobytes() for b in np.load(f)["board"])
    player = bgsage.BgBotAnalyzer(eval_level="1ply", cubeful=False, parallel_threads=1)
    rng = np.random.default_rng(seed)
    items, b = [], start_position()
    while len(items) < n:
        d1, d2 = int(rng.integers(1, 7)), int(rng.integers(1, 7))
        if rng.random() < 0.5 and b.tobytes() not in seen and len(legal_moves(b, d1, d2)[0]) > 1:
            items.append((b.copy(), d1, d2))
        nb = np.array(player.checker_play([int(x) for x in b], d1, d2).moves[0].board, np.int8)
        b = start_position() if game_result(nb) else flip(nb)
    ranked = Gnubg(2).rank([({"board": b.tolist()}, d1, d2) for b, d1, d2 in items], keep=200)
    data = [(b, d1, d2, {m[0].tobytes(): m[2] for m in r}) for (b, d1, d2), r in zip(items, ranked)]
    with open(path, "wb") as f:
        pickle.dump(data, f)
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="name=path")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=9100)
    ap.add_argument("--ply", type=int, default=0)
    args = ap.parse_args()
    data = [d for d in testset(args.n, args.seed) if len(d[3]) > 1]
    first = None
    for spec in args.models:
        name, path = spec.split("=", 1)
        eng = Engine(path)
        loss = np.full(len(data), np.nan)
        for i, (b, d1, d2, ref) in enumerate(data):
            ours = eng.best_move(b, d1, d2, ply=args.ply).board.tobytes()
            if ours in ref:
                loss[i] = max(ref.values()) - ref[ours]
        x = loss[~np.isnan(loss)]
        res = {"model": name, "ply": args.ply, "seed": args.seed, "decisions": len(x),
               "mean_loss_mppd": round(1000 * float(x.mean()), 2),
               "ci95_mppd": round(1960 * float(x.std(ddof=1)) / math.sqrt(len(x)), 2),
               "blunder_rate_gt_0.08": round(float((x > 0.08).mean()), 4)}
        if first is None:
            first = (name, loss)
        else:
            d = loss - first[1]
            d = d[~np.isnan(d)]
            res["minus_" + first[0]] = round(1000 * float(d.mean()), 2)
            res["paired_ci95"] = round(1960 * float(d.std(ddof=1)) / math.sqrt(len(d)), 2)
        res["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(os.path.join(ROOT, "logs", "fresh_error.jsonl"), "a") as f:
            f.write(json.dumps(res) + "\n")
        print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()

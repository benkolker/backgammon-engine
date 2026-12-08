"""Cubeful match play between two models (full cube, Crawford, 0-ply).

    python tools/match_bench.py --a NEW.npz --b OLD.npz --pairs 1000 --length 5

Each pair plays two matches with the same random seed and seats swapped. Dice
streams are shared only while both matches follow the same course, so pairing
removes less luck than in the single-game benchmarks.
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from bgengine.bot import Bot  # noqa: E402
from bgengine.engine import Engine  # noqa: E402
from bgengine.game import Game, MatchState  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def play_match(bots, length, seed):
    """Returns the winning seat."""
    m = MatchState(length=length)
    k = 0
    while not m.over:
        g = Game(m, seed=seed * 1000 + k)
        k += 1
        while g.winner is None:
            bots[g.turn].play_turn(g, opponent=bots[1 - g.turn])
    return int(np.argmax(m.score))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--pairs", type=int, default=1000)
    ap.add_argument("--length", type=int, default=5)
    ap.add_argument("--seed", type=int, default=500)
    args = ap.parse_args()
    a = Bot(Engine(args.a), ply=0, cube_ply=0)
    b = Bot(Engine(args.b), ply=0, cube_ply=0)
    wins = []
    for i in range(args.pairs):
        s = args.seed + i
        wins.append(((play_match((a, b), args.length, s) == 0) + (play_match((b, a), args.length, s) == 1)) / 2)
    w = np.array(wins, float)
    res = {"a": args.a, "b": args.b, "length": args.length, "matches": 2 * args.pairs,
           "a_match_win_rate": round(float(w.mean()), 4),
           "ci95": round(1.96 * float(w.std(ddof=1)) / math.sqrt(len(w)), 4),
           "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    with open(os.path.join(ROOT, "logs", "match_bench.jsonl"), "a") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps(res))


if __name__ == "__main__":
    main()

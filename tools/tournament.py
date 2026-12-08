"""Round of head-to-head matches (1/3/5/7 points), full cube and Crawford rules.

    python tools/tournament.py --matches 1000 --seed 7000 champ=PATH a=PATH ... [--only champ,a b,c]

Every matchup uses the same seeds. Match 2k and 2k+1 share a seed with seats
swapped; the confidence interval is computed over those pairs. Finished
matchups already in the output file are skipped, so an interrupted run resumes.
"""
import argparse
import itertools
import json
import math
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_BOTS = {}


def _bot(path, ply):
    from bgengine.bot import Bot
    from bgengine.engine import Engine
    if (path, ply) not in _BOTS:
        _BOTS[path, ply] = Bot(Engine(path), ply=ply, cube_ply=0)
    return _BOTS[path, ply]


def _pair(job):
    from match_bench import play_match
    a, b, length, seed, ply = job
    x, y = _bot(a, ply), _bot(b, ply)
    return int(play_match((x, y), length, seed) == 0) + int(play_match((y, x), length, seed) == 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="name=path")
    ap.add_argument("--matches", type=int, default=1000)
    ap.add_argument("--lengths", default="1,3,5,7")
    ap.add_argument("--seed", type=int, default=7000)
    ap.add_argument("--ply", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", nargs="*", help="matchups like champ,a")
    ap.add_argument("--out", default=os.path.join(ROOT, "logs", "tournament.jsonl"))
    args = ap.parse_args()
    models = dict(m.split("=", 1) for m in args.models)
    games = [tuple(x.split(",")) for x in args.only] if args.only else list(itertools.combinations(models, 2))
    done = set()
    if os.path.exists(args.out):
        for line in open(args.out):
            r = json.loads(line)
            done.add((r["a"], r["b"], r["length"], r["seed"], r["ply"], r["matches"]))
    os.environ["NUMBA_NUM_THREADS"] = "1"
    pairs = args.matches // 2
    with Pool(args.workers) as pool:
        for length in map(int, args.lengths.split(",")):
            for a, b in games:
                if (a, b, length, args.seed, args.ply, 2 * pairs) in done:
                    continue
                jobs = [(models[a], models[b], length, args.seed + i, args.ply) for i in range(pairs)]
                wins = np.array(pool.map(_pair, jobs, chunksize=4), float)
                rate = float(wins.mean() / 2)
                ci = 1.96 * float((wins / 2).std(ddof=1)) / math.sqrt(pairs)
                p = min(max(rate, 1e-3), 1 - 1e-3)
                res = {"a": a, "b": b, "length": length, "matches": 2 * pairs, "seed": args.seed, "ply": args.ply,
                       "a_wins": int(wins.sum()), "b_wins": int(2 * pairs - wins.sum()),
                       "a_win_rate": round(rate, 4), "ci95": round(ci, 4),
                       "elo_diff": round(400 * math.log10(p / (1 - p)), 1),
                       "significant": bool(abs(rate - 0.5) > ci), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
                with open(args.out, "a") as f:
                    f.write(json.dumps(res) + "\n")
                print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()

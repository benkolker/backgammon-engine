"""Benchmark a model against GNU Backgammon.

    python tools/gnubg_bench.py error --model M.npz --ply 0        # vs gnubg 2-ply ranking
    python tools/gnubg_bench.py games --model M.npz --pairs 1000   # play gnubg 0-ply

`games` runs all games in lockstep so gnubg is called once per turn for the whole
batch. Duplicate dice, seats swapped, cubeless. `error` uses the same fixed
positions as tools/error_rate.py; equities are gnubg's own (cubeful) ones.
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from bgengine.board import flip, start_position  # noqa: E402
from bgengine.engine import Engine  # noqa: E402
from bgengine.gnubg import Gnubg  # noqa: E402
from bgengine.rules import game_result  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def record(res):
    res["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    with open(os.path.join(ROOT, "logs", "gnubg_bench.jsonl"), "a") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps(res), flush=True)


def error(args, eng):
    import pickle
    from error_rate import build_testset
    boards, dice = build_testset(1000)
    cache = os.path.join(ROOT, "data", "gnubg_ref_2ply.pkl")  # our own file
    if os.path.exists(cache):
        with open(cache, "rb") as f:
            ref = pickle.load(f)
    else:
        items = [({"board": b.tolist()}, int(d[0]), int(d[1])) for b, d in zip(boards, dice)]
        ref = [{m[0].tobytes(): m[2] for m in moves} for moves in Gnubg(2).rank(items, keep=200)]
        with open(cache, "wb") as f:
            pickle.dump(ref, f)
    losses, missing = [], 0
    for b, (d1, d2), r in zip(boards, dice, ref):
        if len(r) < 2:
            continue
        ours = eng.best_move(b, int(d1), int(d2), ply=args.ply).board.tobytes()
        if ours not in r:
            missing += 1
            continue
        losses.append(max(r.values()) - r[ours])
    x = np.array(losses)
    record({"kind": "error", "model": args.model, "ply": args.ply, "ref": "gnubg 2-ply", "decisions": len(x),
            "not_listed_by_gnubg": missing, "mean_loss_mppd": round(1000 * float(x.mean()), 2),
            "ci95_mppd": round(1960 * float(x.std(ddof=1)) / math.sqrt(len(x)), 2),
            "blunder_rate_gt_0.08": round(float((x > 0.08).mean()), 4)})


def games(args, eng):
    gnu = Gnubg(args.gnubg_ply)
    rng = np.random.default_rng(args.seed)
    dice = rng.integers(1, 7, size=(args.pairs, 600, 2))
    for k in range(args.pairs):
        while dice[k, 0, 0] == dice[k, 0, 1]:
            dice[k, 0, 1] = rng.integers(1, 7)
    n = 2 * args.pairs
    boards = [start_position() for _ in range(n)]
    ours = [g % 2 == 0 for g in range(n)]  # whose turn: game 2k we start, 2k+1 gnubg
    result = np.zeros(n)
    live = list(range(n))
    turn = 0
    while live and turn < 600:
        gnu_ids = []
        moves = {}
        for g in live:
            d1, d2 = (int(v) for v in dice[g // 2, turn])
            if ours[g]:
                moves[g] = eng.best_move(boards[g], d1, d2, ply=args.ply).board
            else:
                gnu_ids.append((g, d1, d2))
        ranked = gnu.rank([({"board": boards[g].tolist()}, d1, d2) for g, d1, d2 in gnu_ids], keep=1)
        for (g, d1, d2), r in zip(gnu_ids, ranked):
            if r:
                moves[g] = r[0][0]
            else:  # forced or no move: gnubg prints no list
                from bgengine.movegen import legal_moves
                legal, _ = legal_moves(boards[g], d1, d2)
                if len(legal) != 1:
                    raise RuntimeError(f"gnubg gave no move among {len(legal)}: {boards[g].tolist()} {d1}{d2}")
                moves[g] = legal[0]
        still = []
        for g in live:
            nb = moves[g]
            r = game_result(nb)
            if r:
                result[g] = r if ours[g] else -r
            else:
                boards[g], ours[g] = flip(nb), not ours[g]
                still.append(g)
        live = still
        turn += 1
        if turn % 10 == 0:
            print(f"turn {turn}, {len(live)} games running", flush=True)
    pm = result.reshape(-1, 2).mean(1)
    record({"kind": "games", "model": args.model, "ply": args.ply, "opponent": f"gnubg {args.gnubg_ply}-ply",
            "games": n, "unfinished": len(live), "ppg": round(float(pm.mean()), 4),
            "ci95": round(1.96 * float(pm.std(ddof=1)) / math.sqrt(len(pm)), 4), "seed": args.seed})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("error", "games"))
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "champion.npz"))
    ap.add_argument("--ply", type=int, default=0)
    ap.add_argument("--pairs", type=int, default=1000)
    ap.add_argument("--gnubg-ply", type=int, default=0)
    ap.add_argument("--seed", type=int, default=300)
    args = ap.parse_args()
    (error if args.what == "error" else games)(args, Engine(args.model))


if __name__ == "__main__":
    main()

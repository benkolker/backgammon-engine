"""Checker-play error rate measured against a reference engine (Open Sage).

    python tools/error_rate.py --model models/champion.npz --ply 0 --n 1000 --ref 3ply

1. A fixed, engine-neutral test set is built once: positions + rolls from games
   in which Open Sage (static level) plays both sides, seed 2026
   (cached in data/testset_<n>.npz).
2. For each non-forced decision our engine picks a play. The reference engine
   scores its own best play and ours (forced into its candidate list) at the
   reference level, cubeless.
3. Reported: mean equity loss per unforced decision in millipoints (mEMG
   cubeless), the share of decisions with any error > 0.02 ("errors") and
   > 0.08 ("blunders"), and a PR-like figure (500 x mean loss per unforced
   decision).

Caveats (also in BENCHMARKS.md): the numbers measure disagreement with the
reference engine, not absolute error; the reference makes mistakes too, and a
stronger engine than the reference would be penalised where it is right.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build_testset(n, seed=2026):
    import bgsage
    from bgengine.board import start_position, flip
    from bgengine.movegen import legal_moves
    from bgengine.rules import game_result
    path = os.path.join(ROOT, "data", f"testset_{n}.npz")
    if os.path.exists(path):
        z = np.load(path)
        return z["boards"], z["dice"]
    a = bgsage.BgBotAnalyzer(eval_level="1ply", cubeful=False, parallel_threads=1)
    rng = np.random.default_rng(seed)
    boards, dice = [], []
    b = start_position()
    while len(boards) < n:
        d1, d2 = int(rng.integers(1, 7)), int(rng.integers(1, 7))
        legal, _ = legal_moves(b, d1, d2)
        if len(legal) > 1 and rng.random() < 0.5:  # sample half the unforced decisions
            boards.append(b.copy()); dice.append((d1, d2))
        r = a.checker_play([int(x) for x in b], d1, d2)
        nb = np.array(r.moves[0].board, dtype=np.int8)
        b = start_position() if game_result(nb) else flip(nb)
    boards, dice = np.array(boards, dtype=np.int8), np.array(dice, dtype=np.int64)
    np.savez(path, boards=boards, dice=dice)
    return boards, dice


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "champion.npz"))
    ap.add_argument("--ply", type=int, default=0)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--ref", default="3ply", help="Open Sage level for the reference (XG naming)")
    ap.add_argument("--no-bearoff", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="use only the first K positions of the set")
    args = ap.parse_args()
    import bgsage
    from bgengine.engine import Engine
    boards, dice = build_testset(args.n)
    if args.limit:
        boards, dice = boards[:args.limit], dice[:args.limit]
    ref =bgsage.BgBotAnalyzer(eval_level=args.ref, cubeful=False)
    if args.model.startswith("sage:"):  # calibrate: score Open Sage itself at some level
        sp = bgsage.BgBotAnalyzer(eval_level=args.model.split(":")[1], cubeful=False, parallel_threads=1)

        class _E:
            def best_move(self, b, d1, d2, ply=0):
                r = sp.checker_play([int(x) for x in b], d1, d2)
                return type("C", (), {"board": np.array(r.moves[0].board, dtype=np.int8)})
        eng = _E()
        args.model = os.path.join(ROOT, args.model.replace(":", "_"))
    else:
        eng = Engine(args.model, use_bearoff=not args.no_bearoff)
    cache_path = os.path.join(ROOT, "data", f"refcache_{args.ref}.json")
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    losses = []
    t = time.time()
    for b, (d1, d2) in zip(boards, dice):
        ours = eng.best_move(b, int(d1), int(d2), ply=args.ply).board
        key = b.tobytes().hex() + f"{d1}{d2}"
        okey = ours.tobytes().hex()
        entry = cache.get(key, {})
        if "best" not in entry or okey not in entry:
            r = ref.checker_play([int(x) for x in b], int(d1), int(d2), force_boards=[[int(x) for x in ours]])
            entry["best"] = max(m.cubeless_equity for m in r.moves)
            for m in r.moves:
                entry[np.array(m.board, dtype=np.int8).tobytes().hex()] = m.cubeless_equity
            cache[key] = entry
        losses.append(max(0.0, entry["best"] - entry[okey]))
    json.dump(cache, open(cache_path, "w"))
    L = np.array(losses)
    se = L.std(ddof=1) / np.sqrt(len(L))
    res = {"model": os.path.relpath(args.model, ROOT), "ply": args.ply, "bearoff": not args.no_bearoff,
           "testset": f"{args.n}" + (f"[:{args.limit}]" if args.limit else ""),
           "ref": f"sage:{args.ref}", "decisions": len(L),
           "mean_loss_mppd": round(1000 * L.mean(), 2), "ci95_mppd": round(1000 * 1.96 * se, 2),
           "pr_like": round(500 * L.mean(), 2),
           "error_rate_gt_0.02": round(float((L > 0.02).mean()), 4),
           "blunder_rate_gt_0.08": round(float((L > 0.08).mean()), 4),
           "seconds": round(time.time() - t, 1), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(os.path.join(ROOT, "logs", "error_rates.jsonl"), "a") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps(res))


if __name__ == "__main__":
    main()

"""Cube-decision error against Open Sage on a fixed set of positions.

    python tools/cube_error.py --n 1500 --ref 2ply [--probs sage|model]

--probs sage  feeds Open Sage's probabilities into OUR cube formulas, isolating
              the cube logic from the network.
--probs model uses our network (0-ply) as well.
Loss is in Open Sage's equity units: what the reference says our action gives up.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# (my_away, opp_away, post_crawford); (0, 0) is a money game
SCORES = [(0, 0), (0, 0), (0, 0), (5, 5), (3, 5), (5, 3), (2, 4), (4, 2), (7, 7), (2, 2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--ref", default="2ply")
    ap.add_argument("--probs", choices=("sage", "model"), default="sage")
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "champion.npz"))
    args = ap.parse_args()
    import bgsage
    from bgengine.board import start_position, flip
    from bgengine.cube import CubeState, CENTER, ME, cube_decision
    from bgengine.engine import Engine
    from bgengine.movegen import legal_moves
    from bgengine.rules import game_result

    eng = Engine(args.model)
    player = bgsage.BgBotAnalyzer(eval_level="1ply", cubeful=False, parallel_threads=1)
    rng = np.random.default_rng(77)
    boards, b = [], start_position()
    while len(boards) < args.n:
        d1, d2 = int(rng.integers(1, 7)), int(rng.integers(1, 7))
        r = player.checker_play([int(x) for x in b], d1, d2)
        nb = np.array(r.moves[0].board, dtype=np.int8)
        if game_result(nb):
            b = start_position()
            continue
        b = flip(nb)
        if rng.random() < 0.35:
            boards.append(b.copy())

    queries = []
    for i, bd in enumerate(boards):
        a, o = SCORES[i % len(SCORES)]
        owner = "centered" if rng.random() < 0.7 else "player"
        value = 1 if owner == "centered" else 2
        if a and value >= a:
            owner, value = "centered", 1
        queries.append({"board": [int(x) for x in bd], "cube_value": value, "cube_owner": owner,
                        "away1": a, "away2": o, "is_crawford": False})
    refs = {}
    for match in (False, True):  # batch calls must not mix money and match
        ids = [i for i, q in enumerate(queries) if bool(q["away1"]) == match]
        for i, r in zip(ids, bgsage.batch_evaluate([queries[i] for i in ids], eval_level=args.ref,
                                                   jacoby=False, beaver=False)):
            refs[i] = r

    losses = {"money": [], "match": []}
    wrong = {"money": 0, "match": 0}
    for i, q in enumerate(queries):
        r = refs[i]
        bd = np.array(q["board"], dtype=np.int8)
        cs = CubeState(value=q["cube_value"], owner=CENTER if q["cube_owner"] == "centered" else ME)
        if q["away1"]:
            cs.match_length, cs.my_away, cs.opp_away = max(q["away1"], q["away2"]), q["away1"], q["away2"]
        if args.probs == "sage":
            pr = r.probs
            p = np.array([pr.win, pr.gammon_win, pr.backgammon_win, pr.gammon_loss, pr.backgammon_loss])
        else:
            p = eng.evaluate(bd, 0)
        d = cube_decision(p, cs, bd)
        dbl_val = min(r.equity_dt, r.equity_dp)
        double_loss = max(r.equity_nd, dbl_val) - (dbl_val if d.double else r.equity_nd)
        take_val = r.equity_dt if d.take else r.equity_dp
        take_loss = take_val - dbl_val  # the taker wants the smaller doubler equity
        k = "match" if q["away1"] else "money"
        losses[k] += [double_loss, take_loss]
        wrong[k] += int(double_loss > 0.02) + int(take_loss > 0.02)
    res = {"probs": args.probs, "ref": f"sage:{args.ref}", "positions": args.n,
           "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    for k, v in losses.items():
        v = np.array(v)
        res[k] = {"decisions": len(v), "mean_loss_mp": round(1000 * float(v.mean()), 2),
                  "ci95_mp": round(1960 * float(v.std(ddof=1)) / np.sqrt(len(v)), 2),
                  "errors_gt_0.02": wrong[k]}
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    with open(os.path.join(ROOT, "logs", "cube_errors.jsonl"), "a") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps(res))


if __name__ == "__main__":
    main()

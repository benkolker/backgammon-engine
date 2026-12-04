"""Measure raw speeds on this machine (single thread unless noted).

    python tools/throughput.py [model]
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402


def rate(fn, seconds=3.0):
    fn()
    n = 0
    t = time.time()
    while time.time() - t < seconds:
        n += fn()
    return n / (time.time() - t)


def main(model):
    from numba import set_num_threads
    from bgengine.board import start_position, flip
    from bgengine.movegen import legal_moves
    from bgengine.rules import game_result
    from bgengine.engine import Engine
    from bgengine.search import eval_afters
    set_num_threads(1)
    rng = np.random.default_rng(0)
    pos = []
    b = start_position()
    while len(pos) < 500:
        d = (int(rng.integers(1, 7)), int(rng.integers(1, 7)))
        pos.append((b.copy(), d))
        bs, _ = legal_moves(b, *d)
        nb = bs[rng.integers(len(bs))]
        b = start_position() if game_result(nb) else flip(nb)
    eng = Engine(model)
    res = {}

    def mg():
        for b, d in pos:
            legal_moves(b, *d)
        return len(pos)
    res["movegen_calls_per_s"] = round(rate(mg))
    allb = np.concatenate([legal_moves(b, *d)[0] for b, d in pos[:200]])

    def ev():
        eval_afters(eng.ctx, allb, 0, 4)
        return len(allb)
    res["static_evals_per_s"] = round(rate(ev))
    for ply in (0, 1, 2):
        sub = pos[:40] if ply < 2 else pos[:6]

        def mv():
            for b, d in sub:
                eng.best_move(b, *d, ply=ply)
            return len(sub)
        res[f"move_decisions_per_s_{ply}ply"] = round(rate(mv, 4.0), 2)
    res["threads"] = 1
    res["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    print(json.dumps(res, indent=1))
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs",
                           "throughput.jsonl"), "a") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)

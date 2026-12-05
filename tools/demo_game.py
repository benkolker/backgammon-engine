"""Play one demo game, engine vs another computer player, and print it move by move.

    python tools/demo_game.py [--opp heuristic|sage:1ply] [--seed N] [--ply 1]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from bgengine.board import start_position, flip, to_string, pip_counts  # noqa: E402
from bgengine.benchmark import make_player  # noqa: E402
from bgengine.engine import Engine, hit_marks  # noqa: E402
from bgengine.movegen import legal_moves  # noqa: E402
from bgengine.rules import game_result  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opp", default="heuristic")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--ply", type=int, default=1)
    args = ap.parse_args()
    eng = Engine()
    opp = make_player(args.opp, False)
    rng = np.random.default_rng(args.seed)
    names = ("bgengine (X)", f"{opp.name} (O)")
    b = start_position()
    d1, d2 = 0, 0
    while d1 == d2:
        d1, d2 = int(rng.integers(1, 7)), int(rng.integers(1, 7))
    turn = 0 if d1 > d2 else 1
    first = True
    n = 0
    while True:
        if not first:
            d1, d2 = int(rng.integers(1, 7)), int(rng.integers(1, 7))
        first = False
        n += 1
        if turn == 0:
            c = eng.best_move(b, d1, d2, ply=args.ply)
            nb, text = c.board, f"{c.text}   (win {100*c.probs[0]:.0f}%)"
        else:
            nb = opp.choose(b, d1, d2)
            boards, moves = legal_moves(b, d1, d2)
            i = next(k for k in range(len(boards)) if np.array_equal(boards[k], nb))
            text = hit_marks(b, moves[i])
        print(f"{n:>3}. {names[turn]:<22} rolls {d1}-{d2}: {text}")
        r = game_result(nb)
        if r:
            final = nb if turn == 0 else flip(nb)
            kind = {1: "a single game (1 point)", 2: "a GAMMON (2 points)", 3: "a BACKGAMMON (3 points)"}[r]
            print("\nFinal position (X = bgengine):\n" + to_string(final))
            print(f"\n*** {names[turn]} wins {kind} ***")
            return
        b = flip(nb)
        turn = 1 - turn


if __name__ == "__main__":
    main()

"""Cross-check bgengine's move generator against Open Sage (bgsage) on positions
from random games. bgsage is only used at runtime as an external reference;
none of its code is copied (see LICENSES.md).

    python tools/crosscheck_bgsage.py [positions]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import bgsage  # noqa: E402

from bgengine.board import start_position, flip  # noqa: E402
from bgengine.movegen import legal_moves  # noqa: E402
from bgengine.rules import game_result  # noqa: E402


def main(n=20000, seed=9):
    rng = np.random.default_rng(seed)
    b = start_position()
    mism = 0
    withbar = 0
    total_plays = 0
    for _ in range(n):
        d1, d2 = int(rng.integers(1, 7)), int(rng.integers(1, 7))
        mine_b, _ = legal_moves(b, d1, d2)
        mine = {tuple(int(v) for v in x) for x in mine_b}
        theirs = {tuple(int(v) for v in t) for t in bgsage.possible_moves([int(v) for v in b], d1, d2)}
        total_plays += len(mine)
        if mine != theirs:
            mism += 1
            if mism <= 3:
                print("MISMATCH", b.tolist(), d1, d2, len(mine), len(theirs))
        if b[0] or b[25]:
            withbar += 1
        nb = mine_b[rng.integers(len(mine_b))]
        b = start_position() if game_result(nb) else flip(nb)
    print(f"compared {n} positions ({withbar} with checkers on the bar, {total_plays} plays): "
          f"{mism} mismatches")
    return mism


if __name__ == "__main__":
    sys.exit(1 if main(int(sys.argv[1]) if len(sys.argv) > 1 else 20000) else 0)

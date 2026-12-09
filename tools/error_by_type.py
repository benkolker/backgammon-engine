"""Checker error against gnubg 2-ply, split by type of position.

    python tools/error_by_type.py [model.npz] [ply]

Uses the held-out sets built by tools/fresh_error.py (data/fresh_*.pkl).
"""
import glob
import os
import pickle
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from bgengine.bearoff import is_bearoff  # noqa: E402
from bgengine.board import is_contact  # noqa: E402
from bgengine.engine import Engine  # noqa: E402


def kind(b):
    """A rough, rule-based label for the position the player on roll faces."""
    if is_bearoff(b):
        return "bearoff"
    if not is_contact(b):
        return "race"
    if b[25] > 0:
        return "on the bar"
    anchors = sum(1 for i in range(19, 25) if b[i] >= 2)
    if anchors >= 2:
        return "back game (2+ anchors)"
    if any(b[i] > 0 for i in range(1, 7) if all(b[j] >= 0 for j in range(1, 7))) and b[0] > 0:
        return "attacking (opponent on bar)"
    if anchors == 1:
        return "holding (1 anchor)"
    mine_home = sum(1 for i in range(1, 7) if b[i] >= 2)
    back = sum(int(b[i]) for i in range(19, 25) if b[i] > 0)
    if back == 0:
        return "all escaped, still contact"
    return "blots back, home weak" if mine_home < 3 else "blots back, home strong"


def losses(path, ply):
    """Equity lost per held-out decision, grouped by position type."""
    eng = Engine(path)
    data = []
    for f in sorted(glob.glob(os.path.join(ROOT, "data", "fresh_*.pkl"))):
        with open(f, "rb") as fh:       # our own files
            data += pickle.load(fh)
    groups = {}
    for b, d1, d2, ref in data:
        if len(ref) < 2:
            continue
        ours = eng.best_move(b, d1, d2, ply=ply).board.tobytes()
        if ours in ref:
            groups.setdefault(kind(b), []).append(max(ref.values()) - ref[ours])
    return groups


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else None
    ply = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    groups = losses(path, ply)
    total = sum(sum(v) for v in groups.values())
    n = sum(len(v) for v in groups.values())
    print(f"{n} decisions, {ply}-ply, mean loss {1000 * total / n:.2f} millipoints")
    for k, v in sorted(groups.items(), key=lambda kv: -sum(kv[1])):
        v = np.array(v)
        print(f"  {k:<28} n={len(v):5d}  loss {1000 * v.mean():6.2f} ± {1960 * v.std() / np.sqrt(len(v)):5.2f}"
              f"  share of all error {100 * v.sum() / total:5.1f}%  blunders>0.08: {int((v > 0.08).sum())}")


if __name__ == "__main__":
    main()

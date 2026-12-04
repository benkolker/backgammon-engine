"""Build data/bearoff.npz (one-sided 15-checker and two-sided 6-checker databases)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bgengine.bearoff import build, DATA  # noqa: E402

if __name__ == "__main__":
    print(build(DATA))
    print("wrote", DATA)

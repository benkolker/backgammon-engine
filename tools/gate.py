"""Compare a candidate with the champion; optionally promote it.

    python tools/gate.py --candidate models/distill_h256/best.npz [--promote]

Duplicate-dice, cubeless, 0-ply. Promotion needs the whole 95% interval above
zero, and the old champion is kept as models/champion_prev_<time>.npz.
"""
import argparse
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bgengine.arena import head_to_head  # noqa: E402
from bgengine.nn import Net  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--champion", default=os.path.join(ROOT, "models", "champion.npz"))
    ap.add_argument("--pairs", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--promote", action="store_true")
    args = ap.parse_args()
    r = head_to_head(Net.load(args.candidate), Net.load(args.champion), args.pairs, seed=args.seed)
    better = r["ppg"] - r["ci95"] > 0
    print(f"candidate vs champion: {r['ppg']:+.4f} +/- {r['ci95']:.4f} ppg over {r['games']} games: "
          f"{'BETTER' if better else 'not proven better'}")
    promoted = args.promote and better
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    with open(os.path.join(ROOT, "logs", "promotions.jsonl"), "a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "candidate": args.candidate,
                            "champion": args.champion, "seed": args.seed, "promoted": promoted, **r}) + "\n")
    if promoted:
        backup = os.path.join(ROOT, "models", f"champion_prev_{time.strftime('%Y%m%d_%H%M%S')}.npz")
        shutil.copy2(args.champion, backup)
        shutil.copy2(args.candidate, args.champion)
        print(f"promoted; previous champion saved to {backup}")


if __name__ == "__main__":
    main()

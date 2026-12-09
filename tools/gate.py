"""Compare a candidate with the champion head to head. Promotion: tools/pipeline.py.

    python tools/gate.py --candidate models/distill_h256/best.npz 

Duplicate-dice, cubeless, 0-ply.
"""
import argparse
import json
import os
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
    args = ap.parse_args()
    r = head_to_head(Net.load(args.candidate), Net.load(args.champion), args.pairs, seed=args.seed)
    better = r["ppg"] - r["ci95"] > 0
    print(f"candidate vs champion: {r['ppg']:+.4f} +/- {r['ci95']:.4f} ppg over {r['games']} games: "
          f"{'BETTER' if better else 'not proven better'}")
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    with open(os.path.join(ROOT, "logs", "promotions.jsonl"), "a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "candidate": args.candidate,
                            "champion": args.champion, "seed": args.seed, **r}) + "\n")

if __name__ == "__main__":
    main()

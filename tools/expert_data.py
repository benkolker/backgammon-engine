"""Generate an expert-labelled dataset.

    python tools/expert_data.py --n 400000 --teacher sage --level 1ply --out data/expert/sage1

Writes train.npz, val.npz, test.npz and report.json. Format: bgengine/expert.py.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400000)
    ap.add_argument("--teacher", default="sage", choices=("sage", "gnubg"))
    ap.add_argument("--level", default="1ply", help="XG naming: 1ply is static")
    ap.add_argument("--model", help="student used to sample positions (default champion)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--move-fraction", type=float, default=0.02)
    ap.add_argument("--money-only", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from bgengine import expert
    from bgengine.engine import Engine
    t = time.time()
    teacher = expert.TEACHERS[args.teacher](args.level)
    d = expert.build(teacher, Engine(args.model), args.n, args.seed, args.move_fraction, args.money_only)
    problems = expert.validate(d)
    if problems:
        sys.exit(f"dataset rejected: {problems}")
    os.makedirs(args.out, exist_ok=True)
    sizes = {}
    for name, part in expert.split(d).items():
        np.savez_compressed(os.path.join(args.out, f"{name}.npz"), **part)
        sizes[name] = len(part["board"])
    report = {"teacher": teacher.name, "sizes": sizes, "seconds": round(time.time() - t, 1),
              "disagreement_with_student": expert.disagreement_report(d)}
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

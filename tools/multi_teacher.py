"""Add GNU Backgammon and wildbg labels to an Open Sage dataset, score position
difficulty, and import wildbg's rollout positions.

    python tools/multi_teacher.py --base data/expert/sage1 --out data/expert/multi --gnubg 200000

Writes under --out:
  train/val/test.npz   Sage rows, with probs_sage / probs_gnubg / probs_wildbg (nan
                       where a teacher was not asked), gnubg cube action, spread,
                       difficulty, and `probs` = weighted teacher mean (target)
  rollouts/train.npz   wildbg rollout positions (no cube labels; none exist)
  report.json          counts, teacher versions, disagreement statistics
"""
import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from bgengine.gnubg import Gnubg  # noqa: E402
from bgengine.wildbg import ROLLOUT_FILES, Wildbg, load_rollouts  # noqa: E402

# target weights, ranked by each teacher's distance from gnubg 2-ply (see BENCHMARKS.md)
WEIGHTS = {"sage": 0.4, "gnubg": 0.45, "wildbg": 0.15}


def eq(p):
    return 2 * p[:, 0] - 1 + p[:, 1] - p[:, 3] + p[:, 2] - p[:, 4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gnubg", type=int, default=200000, help="train positions sent to gnubg and wildbg")
    ap.add_argument("--seed", type=int, default=5)
    args = ap.parse_args()
    t0 = time.time()
    gnu, wb = Gnubg(0), Wildbg()
    rng = np.random.default_rng(args.seed)
    report = {"teachers": {"sage": None, "gnubg": gnu.version + " 0-ply", "wildbg": wb.version},
              "target_weights": WEIGHTS, "splits": {}}
    os.makedirs(os.path.join(args.out, "rollouts"), exist_ok=True)
    held_out = set()
    for split in ("train", "val", "test"):
        z = dict(np.load(os.path.join(args.base, f"{split}.npz")))
        n = len(z["board"])
        report["teachers"]["sage"] = json.loads(str(z["meta"]))["teacher"]
        if split == "train":
            # half the budget: hardest for the current student; half: random, for coverage
            want = min(args.gnubg, n)
            hard = np.argsort(-z["disagreement"])[:want // 2]
            rest = np.setdiff1d(np.arange(n), hard)
            ids = np.concatenate([hard, rng.choice(rest, want - len(hard), replace=False)])
        else:
            ids = rng.choice(n, min(n, max(2000, args.gnubg // 20)), replace=False)
            held_out.update(b.tobytes() for b in z["board"])
        queries = [{"board": z["board"][i].tolist(), "away1": int(z["away1"][i]), "away2": int(z["away2"][i]),
                    "cube_value": int(z["cube_value"][i]),
                    "cube_owner": "player" if z["cube_owner"][i] else "centered"} for i in ids]
        res = gnu.evaluate(queries)
        pg = np.full((n, 5), np.nan, np.float32)
        pg[ids] = [r["probs"] for r in res]
        for key in ("eq_nd", "eq_dt", "eq_dp"):
            col = np.full(n, np.nan, np.float32)
            col[ids] = [r.get(key, np.nan) for r in res]
            z[f"gnubg_{key}"] = col
        pw = np.full((n, 5), np.nan, np.float32)
        pw[ids] = wb.evaluate(z["board"][ids])
        ps = z["probs"].copy()
        stack = np.stack([ps, pg, pw])
        w = np.array([WEIGHTS[k] for k in ("sage", "gnubg", "wildbg")])[:, None, None] * ~np.isnan(stack)
        z["probs_sage"], z["probs_gnubg"], z["probs_wildbg"] = ps, pg, pw
        z["probs"] = (np.nansum(stack * w, 0) / w.sum(0)).astype(np.float32)
        e = np.stack([eq(ps), eq(pg), eq(pw)])
        spread = np.full(n, np.nan, np.float32)
        spread[ids] = e[:, ids].max(0) - e[:, ids].min(0)
        z["spread"] = spread
        # difficulty: teachers disagreeing, student being wrong, close checker decision
        z["difficulty"] = (np.nan_to_num(spread) + z["disagreement"]
                           + np.where(np.isnan(z["gap"]), 0, np.maximum(0.05 - z["gap"], 0))).astype(np.float32)
        z["equity"] = eq(z["probs"]).astype(np.float32)
        np.savez_compressed(os.path.join(args.out, f"{split}.npz"), **z)
        d = np.abs(e[:, ids])
        report["splits"][split] = {
            "positions": n, "labelled_by_all_three": len(ids),
            "gnubg_cube_decisions": int(np.isfinite(z["gnubg_eq_nd"]).sum()),
            "mean_abs_equity_diff": {f"{a}-{b}": round(float(np.abs(e[i, ids] - e[j, ids]).mean()), 4)
                                     for (a, i), (b, j) in ((("sage", 0), ("gnubg", 1)), (("sage", 0), ("wildbg", 2)),
                                                            (("gnubg", 1), ("wildbg", 2)))},
            "share_spread_over_0.10": round(float((spread[ids] > 0.10).mean()), 4)}
        del d
        print(split, json.dumps(report["splits"][split]), flush=True)

    boards, probs, src = load_rollouts()
    keep = np.array([b.tobytes() not in held_out for b in boards])
    boards, probs, src = boards[keep], probs[keep], src[keep]
    n = len(boards)
    nan = np.full(n, np.nan, np.float32)
    np.savez_compressed(os.path.join(args.out, "rollouts", "train.npz"), board=boards, probs=probs, source=src,
                        disagreement=np.zeros(n, np.float32), eq_nd=nan, eq_dt=nan, eq_dp=nan,
                        meta=np.array(json.dumps({"teacher": "wildbg rollouts", "files": ROLLOUT_FILES,
                                                  "license": "CC0-1.0"})))
    report["rollout_positions"] = n
    report["rollout_positions_dropped_as_held_out"] = int((~keep).sum())
    report["seconds"] = round(time.time() - t0, 1)
    h = hashlib.sha256()
    for split in ("train", "val", "test"):
        with open(os.path.join(args.out, f"{split}.npz"), "rb") as f:
            h.update(f.read())
    report["dataset_version"] = h.hexdigest()[:12]
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

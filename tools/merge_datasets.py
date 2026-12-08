"""Concatenate training sets (the validation set is taken from the first).

    python tools/merge_datasets.py --out data/expert/multi_wb data/expert/multi data/expert/multi/rollouts

Rows whose position is already present, or is in the first set's val/test, are dropped.
"""
import argparse
import json
import os
import shutil

import numpy as np

KEYS = ("board", "probs", "disagreement", "eq_nd", "eq_dt", "eq_dp")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    seen = set()
    for split in ("val", "test"):
        seen.update(b.tobytes() for b in np.load(os.path.join(args.sets[0], f"{split}.npz"))["board"])
    parts, counts = {k: [] for k in KEYS}, {}
    for s in args.sets:
        z = np.load(os.path.join(s, "train.npz"))
        boards = z["board"]
        keep = np.zeros(len(boards), bool)
        for i, b in enumerate(boards):
            key = b.tobytes()
            if key not in seen:
                seen.add(key)
                keep[i] = True
        for k in KEYS:
            parts[k].append(z[k][keep])
        counts[s] = int(keep.sum())
    os.makedirs(args.out, exist_ok=True)
    meta = {"merged": counts, "teacher": "multi"}
    np.savez_compressed(os.path.join(args.out, "train.npz"), meta=np.array(json.dumps(meta)),
                        **{k: np.concatenate(v) for k, v in parts.items()})
    for split in ("val", "test"):
        shutil.copy2(os.path.join(args.sets[0], f"{split}.npz"), os.path.join(args.out, f"{split}.npz"))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()

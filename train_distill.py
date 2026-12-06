"""Train nets on gnubg-labelled positions (resumable dataset, several sizes).

usage: python train_distill.py --positions 1500000 --label-plies 2 --hidden 128 256
       --epochs 30 [--out models] [--data datasets]
Each size is saved as OUT/dist_p{plies}_h{hidden}/distilled.npz.
"""
import argparse, json, time
from pathlib import Path

import numpy as np

from bgbot.distill import fit, make_dataset
from bgbot.net import Net

ap = argparse.ArgumentParser()
ap.add_argument("--positions", type=int, default=1_500_000)
ap.add_argument("--label-plies", type=int, default=2)
ap.add_argument("--hidden", type=int, nargs="+", default=[128, 256])
ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--lr", type=float, default=1.0)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--out", default="models"); ap.add_argument("--data", default="datasets")
a = ap.parse_args()
t = time.time()
X, Y = make_dataset(a.positions, seed=a.seed, plies=a.label_plies, chunk_dir=a.data,
                    log=lambda m: print("[data]", m, flush=True))
print(f"[data] {len(X)} positions ready ({time.time() - t:.0f}s)", flush=True)
X = X.astype(np.float32)
nval = min(20_000, len(X) // 10)
for h in a.hidden:
    run = f"dist_p{a.label_plies}_h{h}"
    d = Path(a.out) / run; d.mkdir(parents=True, exist_ok=True)
    if (d / "distilled.npz").exists():
        print(f"[{run}] already trained, skipping", flush=True); continue
    (d / "config.json").write_text(json.dumps(vars(a) | {"hidden": h, "kind": "distill",
                                                       "started": time.strftime("%F %T")}, indent=1))
    log = open(d / "train.log", "a")
    def out(m, run=run, log=log):
        print(f"[{run}] {m}", flush=True); log.write(m + "\n"); log.flush()
    net = Net(h, seed=a.seed)
    fit(net, X[nval:], Y[nval:], a.epochs, a.lr, Xval=X[:nval], Yval=Y[:nval], log=out)
    net.save(d / "distilled.npz", {"kind": "distill", "positions": len(X),
                                   "label_plies": a.label_plies, "epochs": a.epochs})
    out("saved distilled.npz")

"""Train a net on gnubg-labelled positions.

usage: python train_distill.py RUN --positions 1000000 --hidden 128 --epochs 10
       [--init models/x/g0010000.npz] [--out models]
"""
import argparse, json, time
from pathlib import Path

import numpy as np

from bgbot.distill import fit, make_dataset
from bgbot.net import Net

ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("--positions", type=int, default=1_000_000)
ap.add_argument("--hidden", type=int, default=128); ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--lr", type=float, default=0.5); ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--init"); ap.add_argument("--out", default="models")
a = ap.parse_args()
d = Path(a.out) / a.run; d.mkdir(parents=True, exist_ok=True)
(d / "config.json").write_text(json.dumps(vars(a) | {"started": time.strftime("%F %T"), "kind": "distill"}, indent=1))
log = open(d / "train.log", "a")
def out(m): print(f"[{a.run}] {m}", flush=True); log.write(m + "\n"); log.flush()
data = d / "dataset.npz"
if data.exists():
    z = np.load(data); X, Y = z["X"], z["Y"]; out(f"loaded {len(X)} positions")
else:
    t = time.time(); X, Y = make_dataset(a.positions, seed=a.seed)
    np.savez_compressed(data, X=X.astype(np.float16), Y=Y)
    out(f"generated {len(X)} labelled positions in {time.time() - t:.0f}s")
X = X.astype(np.float32)
nval = min(20_000, len(X) // 10)
net = Net.load(a.init) if a.init else Net(a.hidden, seed=a.seed)
fit(net, X[nval:], Y[nval:], a.epochs, a.lr, Xval=X[:nval], Yval=Y[:nval], log=out)
net.games_trained = 0
net.save(d / "distilled.npz", {"kind": "distill", "positions": len(X), "epochs": a.epochs})
out("saved distilled.npz")

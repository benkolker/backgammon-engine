"""Train a TD self-play net. Snapshots are never overwritten.

usage: python train_td.py RUN_NAME --games 100000 --lr 0.1 --hidden 80 --seed 1
       [--lr-final 0.02] [--hours 2] [--out models] [--resume]

--resume continues from the newest snapshot in OUT/RUN_NAME (for Colab
disconnects). --hours stops cleanly at a snapshot boundary after that long.
The learning rate decays linearly from --lr to --lr-final over --games.
"""
import argparse
import json
import time
from pathlib import Path

from bgbot.net import Net, train

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--games", type=int, default=100_000)
ap.add_argument("--lr", type=float, default=0.1)
ap.add_argument("--lr-final", type=float, default=None)
ap.add_argument("--hidden", type=int, default=80)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--snapshot", type=int, default=10_000)
ap.add_argument("--hours", type=float, default=None)
ap.add_argument("--out", default="models")
ap.add_argument("--resume", action="store_true")
a = ap.parse_args()
lr_final = a.lr if a.lr_final is None else a.lr_final

d = Path(a.out) / a.run
d.mkdir(parents=True, exist_ok=True)
snaps = sorted(d.glob("g*.npz"))
if a.resume and snaps:
    net = Net.load(snaps[-1])
    print(f"resuming from {snaps[-1].name}", flush=True)
else:
    net = Net(a.hidden, seed=a.seed)
    (d / "config.json").write_text(json.dumps(vars(a) | {"started": time.strftime("%F %T")}, indent=1))

log = open(d / "train.log", "a")


def out(msg):
    print(f"[{a.run}] {msg}", flush=True)
    log.write(msg + "\n")
    log.flush()


t_end = time.time() + a.hours * 3600 if a.hours else None
while net.games_trained < a.games:
    if t_end and time.time() > t_end:
        out(f"time budget reached at {net.games_trained} games")
        break
    n = min(a.snapshot, a.games - net.games_trained)
    frac = net.games_trained / a.games
    lr = a.lr + (lr_final - a.lr) * frac
    train(net, n, lr, seed=a.seed * 7919 + net.games_trained, log_every=0)
    net.save(d / f"g{net.games_trained:07d}.npz", {"lr": lr, "seed": a.seed, "run": a.run})
    out(f"snapshot g{net.games_trained:07d}  lr {lr:.4f}")

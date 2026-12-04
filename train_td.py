"""Train a TD self-play net. Snapshots are never overwritten.

usage: python train_td.py RUN_NAME --games 100000 --lr 0.1 --hidden 80 --seed 1
"""
import argparse, json, time
from pathlib import Path
from bgbot.net import Net, train

ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("--games", type=int, default=100_000)
ap.add_argument("--lr", type=float, default=0.1); ap.add_argument("--hidden", type=int, default=80)
ap.add_argument("--seed", type=int, default=1); ap.add_argument("--snapshot", type=int, default=10_000)
a = ap.parse_args()
d = Path("models") / a.run; d.mkdir(parents=True, exist_ok=True)
(d / "config.json").write_text(json.dumps(vars(a) | {"started": time.strftime("%F %T")}, indent=1))
net = Net(a.hidden, seed=a.seed)
log = open(d / "train.log", "a")
def out(msg): print(msg, flush=True); log.write(msg + "\n"); log.flush()
done = 0
while done < a.games:
    n = min(a.snapshot, a.games - done)
    train(net, n, a.lr, seed=a.seed * 7919 + done, log_every=2000, log=out)
    done += n
    net.save(d / f"g{net.games_trained:07d}.npz", {"lr": a.lr, "seed": a.seed})
    out(f"snapshot g{net.games_trained:07d}")

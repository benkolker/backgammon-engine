"""TD self-play training driver with checkpoints, resume, and champion gating.

Usage:
    python tools/train.py --config configs/td_h128.json

Every `eval_every` games the candidate plays a duplicate-dice match against
the current champion of this run. It is promoted (copied to champion.npz)
only if it is ahead by more than the 95% confidence half-width. Every
checkpoint is kept; the champion file is only ever replaced by a model that
beat it. Progress goes to <run_dir>/log.jsonl. Re-running the same command
resumes from <run_dir>/latest.npz.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from bgengine.nn import Net  # noqa: E402
from bgengine.td import train_games  # noqa: E402
from bgengine.arena import head_to_head, fmt  # noqa: E402


def log(run_dir, rec):
    rec["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    with open(os.path.join(run_dir, "log.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


def lr_at(cfg, games):
    a0, a1, half = cfg["alpha"], cfg.get("alpha_min", cfg["alpha"]), cfg.get("alpha_halflife", 0)
    if not half:
        return a0
    return max(a1, a0 * 0.5 ** (games / half))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--max-games", type=int, default=None, help="override total games")
    args = ap.parse_args()
    cfg = json.load(open(args.config, encoding="utf-8-sig"))  # tolerate a BOM from Windows editors
    run_dir = cfg["run_dir"]
    os.makedirs(os.path.join(run_dir, "checkpoints"), exist_ok=True)
    total = args.max_games or cfg["total_games"]
    latest = os.path.join(run_dir, "latest.npz")
    champ_path = os.path.join(run_dir, "champion.npz")

    if os.path.exists(latest):
        net = Net.load(latest)
        print(f"resuming from {latest} at {net.meta.get('games', 0)} games")
    elif cfg.get("init_from"):
        net = Net.load(cfg["init_from"])
        net.meta = {"games": 0, "init_from": cfg["init_from"]}
    else:
        net = Net(hidden=cfg["hidden"], seed=cfg["seed"])
        net.meta = {"games": 0}
    net.meta["config"] = cfg
    games = int(net.meta.get("games", 0))
    champ = Net.load(champ_path) if os.path.exists(champ_path) else None

    chunk = cfg.get("chunk", 20000)
    eval_every = cfg.get("eval_every", 200000)
    eval_pairs = cfg.get("eval_pairs", 20000)
    next_eval = (games // eval_every + 1) * eval_every
    while games < total:
        n = min(chunk, total - games)
        alpha = lr_at(cfg, games)
        t = time.time()
        moves = train_games(net, n, alpha, seed=cfg["seed"] * 1000003 + games,
                            threads=cfg.get("threads"), exact=cfg.get("targets") == "exact")
        dt = time.time() - t
        games += n
        net.meta["games"] = games
        net.save(latest)
        log(run_dir, {"event": "train", "games": games, "alpha": alpha,
                      "games_per_s": round(n / dt, 1), "moves_per_game": round(moves / n, 1)})
        if games >= next_eval or games >= total:
            next_eval += eval_every
            ck = os.path.join(run_dir, "checkpoints", f"g{games:09d}.npz")
            net.save(ck)
            vs_h = head_to_head(net, "heuristic", 2000, seed=12345)
            rec = {"event": "eval", "games": games, "checkpoint": ck,
                   "vs_heuristic_ppg": vs_h["ppg"], "vs_heuristic_ci": vs_h["ci95"]}
            if champ is None:
                net.save(champ_path)
                champ = net.copy()
                rec["promoted"] = True
            else:
                s = head_to_head(net, champ, eval_pairs, seed=games)
                rec.update({"vs_champion_ppg": s["ppg"], "vs_champion_ci": s["ci95"],
                            "vs_champion_games": s["games"]})
                if s["ppg"] - s["ci95"] > 0:
                    net.save(champ_path)
                    champ = net.copy()
                    rec["promoted"] = True
                else:
                    rec["promoted"] = False
            log(run_dir, rec)


if __name__ == "__main__":
    main()

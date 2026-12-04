"""Heavy jobs for a many-core machine (used by colab/train_and_benchmark.ipynb).

    python colab_run.py train    --out /content/drive/MyDrive/bgbot --hours 3
    python colab_run.py evaluate --out /content/drive/MyDrive/bgbot

train:    one TD run per CPU core over a grid of configs; resumable.
evaluate: newest snapshot of every run plays HeuristicBot and gnubg 0-ply
          (duplicate dice, all cores); the best by ppg vs gnubg 0-ply is copied
          to OUT/best/ and also benchmarked at 1-ply.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from bgbot.bench import run, save

GRID = [  # (name, hidden, lr, lr_final, seed) in priority order
    ("h80_a",  80, 0.10, 0.02, 1),
    ("h128_a", 128, 0.10, 0.02, 1),
    ("h80_b",  80, 0.05, 0.01, 1),
    ("h128_b", 128, 0.05, 0.01, 1),
    ("h200_a", 200, 0.10, 0.02, 1),
    ("h80_c",  80, 0.20, 0.02, 1),
    ("h128_s2", 128, 0.10, 0.02, 2),
    ("h200_b", 200, 0.05, 0.01, 1),
    ("h80_s2", 80, 0.10, 0.02, 2),
    ("h128_c", 128, 0.20, 0.02, 1),
    ("h200_s2", 200, 0.10, 0.02, 2),
    ("h160_a", 160, 0.10, 0.02, 1),
]


def cmd_train(a):
    cores = os.cpu_count() or 1
    configs = GRID[: max(1, min(len(GRID), a.runs or cores))]
    print(f"{cores} CPU cores -> {len(configs)} parallel training runs, {a.hours} h budget", flush=True)
    procs = []
    for name, hidden, lr, lr_final, seed in configs:
        cmd = [sys.executable, "train_td.py", name, "--games", str(a.games), "--hidden", str(hidden),
               "--lr", str(lr), "--lr-final", str(lr_final), "--seed", str(seed),
               "--hours", str(a.hours), "--out", str(Path(a.out) / "models"), "--resume"]
        procs.append(subprocess.Popen(cmd))
    for p in procs:
        p.wait()
    print("training done", flush=True)


def newest(run_dir: Path):
    snaps = sorted(run_dir.glob("g*.npz"))
    return snaps[-1] if snaps else None


def cmd_evaluate(a):
    out = Path(a.out)
    results_path = str(out / "bench_results" / "results.jsonl")
    table = []
    for run_dir in sorted((out / "models").iterdir()):
        snap = newest(run_dir)
        if not snap:
            continue
        spec = f"net:{snap}"
        r_h = run(spec, "heuristic", pairs=a.pairs_heuristic)
        save(r_h, results_path, note=f"{run_dir.name}/{snap.name}")
        r_g = run(spec, "gnubg0", pairs=a.pairs_gnubg)
        save(r_g, results_path, note=f"{run_dir.name}/{snap.name}")
        table.append((r_g.ppg, r_g.ci95, r_h.ppg, r_h.ci95, run_dir.name, snap.name, str(snap)))
        print(f"{run_dir.name:10s} {snap.name}  vs gnubg0 {r_g.ppg:+.3f}±{r_g.ci95:.3f}  "
              f"vs heuristic {r_h.ppg:+.3f}±{r_h.ci95:.3f}", flush=True)
    if not table:
        print("no snapshots found"); return
    table.sort(reverse=True)
    best = table[0]
    best_dir = out / "best"
    best_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(best[6], best_dir / "best.npz")
    r1 = run(f"net1:{best_dir / 'best.npz'}", "gnubg0", pairs=a.pairs_1ply)
    save(r1, results_path, note=f"1-ply {best[4]}/{best[5]}")
    summary = {"date": time.strftime("%F %T"), "cpus": os.cpu_count(),
               "ranking": [{"run": t[4], "snapshot": t[5], "vs_gnubg0": t[0], "ci": t[1],
                            "vs_heuristic": t[2], "ci_h": t[3]} for t in table],
               "best": best[4] + "/" + best[5],
               "best_1ply_vs_gnubg0": {"ppg": r1.ppg, "ci": r1.ci95, "games": r1.games}}
    (best_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--out", default="colab_out"); t.add_argument("--hours", type=float, default=3)
    t.add_argument("--games", type=int, default=2_000_000); t.add_argument("--runs", type=int)
    e = sub.add_parser("evaluate")
    e.add_argument("--out", default="colab_out")
    e.add_argument("--pairs-heuristic", type=int, default=500)
    e.add_argument("--pairs-gnubg", type=int, default=2000)
    e.add_argument("--pairs-1ply", type=int, default=500)
    a = ap.parse_args()
    {"train": cmd_train, "evaluate": cmd_evaluate}[a.cmd](a)

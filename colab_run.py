"""Heavy jobs for a many-core machine (used by colab/train_and_benchmark.ipynb).

    python colab_run.py train    --out /content/drive/MyDrive/bgbot --hours 3
    python colab_run.py evaluate --out /content/drive/MyDrive/bgbot

train:    one TD run per CPU core over a grid of configs; resumable.
distill:  label positions with gnubg (default 2-ply), train nets on them; resumable.
evaluate: every run plays gnubg 0-ply cubeless and with the cube (duplicate dice,
          all cores); the best with the cube goes to OUT/best/ and also plays
          gnubg 1-ply with the cube, and at 1-ply search vs gnubg 0-ply.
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


def cmd_distill(a):
    cmd = [sys.executable, "train_distill.py", "--positions", str(a.positions),
           "--label-plies", str(a.label_plies), "--epochs", str(a.epochs),
           "--out", str(Path(a.out) / "models"), "--data", str(Path(a.out) / "datasets"),
           "--hidden", *[str(h) for h in a.hidden]]
    print(f"{os.cpu_count()} CPU cores; distilling from gnubg {a.label_plies}-ply labels", flush=True)
    subprocess.run(cmd, check=True)


def newest(run_dir: Path):
    if (run_dir / "distilled.npz").exists():
        return run_dir / "distilled.npz"
    snaps = sorted(run_dir.glob("g*.npz"))
    return snaps[-1] if snaps else None


def cmd_evaluate(a):
    """Rank every run by money play WITH the cube vs gnubg 0-ply (cube on)."""
    out = Path(a.out)
    results_path = str(out / "bench_results" / "results.jsonl")
    table = []
    for run_dir in sorted((out / "models").iterdir()):
        snap = newest(run_dir)
        if not snap:
            continue
        spec, note = f"net:{snap}", f"{run_dir.name}/{snap.name}"
        r_nc = run(spec, "gnubg0", pairs=a.pairs_gnubg)
        save(r_nc, results_path, note=note)
        r_c = run(spec, "gnubg0", pairs=a.pairs_gnubg, cube=True)
        save(r_c, results_path, note=note)
        table.append({"run": run_dir.name, "snapshot": snap.name, "path": str(snap),
                      "cubeless": [r_nc.ppg, r_nc.ci95], "cube": [r_c.ppg, r_c.ci95]})
        print(f"{run_dir.name:16s} vs gnubg0: cubeless {r_nc.ppg:+.3f}±{r_nc.ci95:.3f}   "
              f"cube {r_c.ppg:+.3f}±{r_c.ci95:.3f}", flush=True)
    if not table:
        print("no models found"); return
    table.sort(key=lambda t: -t["cube"][0])
    best = table[0]
    best_dir = out / "best"; best_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(best["path"], best_dir / "best.npz")
    extra = {}
    for label, a_spec, b_spec, pairs in (
            ("best_vs_gnubg1_cube", f"net:{best_dir / 'best.npz'}", "gnubg1", a.pairs_strong),
            ("best_1ply_vs_gnubg0_cube", f"net1:{best_dir / 'best.npz'}", "gnubg0", a.pairs_strong)):
        r = run(a_spec, b_spec, pairs=pairs, cube=True)
        save(r, results_path, note=label)
        extra[label] = {"ppg": r.ppg, "ci": r.ci95, "games": r.games}
        print(label, f"{r.ppg:+.3f}±{r.ci95:.3f}", flush=True)
    summary = {"date": time.strftime("%F %T"), "cpus": os.cpu_count(), "ranking": table,
               "best": f"{best['run']}/{best['snapshot']}", **extra}
    (best_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--out", default="colab_out"); t.add_argument("--hours", type=float, default=3)
    t.add_argument("--games", type=int, default=2_000_000); t.add_argument("--runs", type=int)
    dd = sub.add_parser("distill")
    dd.add_argument("--out", default="colab_out"); dd.add_argument("--positions", type=int, default=1_500_000)
    dd.add_argument("--label-plies", type=int, default=2); dd.add_argument("--epochs", type=int, default=30)
    dd.add_argument("--hidden", type=int, nargs="+", default=[128, 256])
    e = sub.add_parser("evaluate")
    e.add_argument("--out", default="colab_out")
    e.add_argument("--pairs-gnubg", type=int, default=1000)
    e.add_argument("--pairs-strong", type=int, default=300)
    a = ap.parse_args()
    {"train": cmd_train, "distill": cmd_distill, "evaluate": cmd_evaluate}[a.cmd](a)

"""Head-to-head benchmarking with duplicate dice and confidence intervals.

Each *pair* plays the same seeded dice twice with the bots swapping seats.
Dice depend only on the seed, never on the moves, so both bots face the same
rolls; most of the luck cancels and far fewer games are needed for a given
precision. The pair average is one sample for the confidence interval.

Results are cubeless points per game (ppg) for bot A.
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass

from .bots import make_bot
from .game import play_game


@dataclass
class BenchResult:
    a: str
    b: str
    pairs: int
    games: int
    ppg: float
    ci95: float
    a_win_rate: float
    a_gammon_rate: float
    a_bg_rate: float
    b_gammon_rate: float
    b_bg_rate: float
    seconds: float
    seed: int

    def summary(self) -> str:
        return (f"{self.a} vs {self.b}: {self.ppg:+.3f} ppg ± {self.ci95:.3f} (95% CI), "
                f"win {self.a_win_rate:.1%}, {self.games} games, {self.seconds:.0f}s")


def _run_chunk(args) -> list[tuple[int, int]]:
    a_spec, b_spec, seeds = args
    a, b = make_bot(a_spec), make_bot(b_spec)
    out = []
    for s in seeds:
        g1 = play_game(a, b, random.Random(s)).points      # A in seat 0
        g2 = -play_game(b, a, random.Random(s)).points     # A in seat 1
        out.append((g1, g2))
    return out


def run(a_spec: str, b_spec: str, pairs: int = 500, seed: int = 1,
        workers: int | None = None) -> BenchResult:
    workers = workers or os.cpu_count() or 1
    seeds = [seed * 1_000_003 + i for i in range(pairs)]
    chunks = [seeds[i::workers] for i in range(workers)]
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        results = [r for part in ex.map(_run_chunk, [(a_spec, b_spec, c) for c in chunks])
                   for r in part]
    secs = time.time() - t0
    games = [g for pair in results for g in pair]
    samples = [(g1 + g2) / 2 for g1, g2 in results]
    n = len(samples)
    mean = sum(samples) / n
    var = sum((x - mean) ** 2 for x in samples) / max(1, n - 1)
    ci = 1.96 * math.sqrt(var / n)
    ng = len(games)
    return BenchResult(
        a=a_spec, b=b_spec, pairs=n, games=ng, ppg=mean, ci95=ci,
        a_win_rate=sum(g > 0 for g in games) / ng,
        a_gammon_rate=sum(g >= 2 for g in games) / ng,
        a_bg_rate=sum(g == 3 for g in games) / ng,
        b_gammon_rate=sum(g <= -2 for g in games) / ng,
        b_bg_rate=sum(g == -3 for g in games) / ng,
        seconds=secs, seed=seed,
    )


def save(result: BenchResult, path: str = "bench_results/results.jsonl", note: str = "") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rec = asdict(result) | {"date": time.strftime("%Y-%m-%d %H:%M"), "note": note,
                            "cpus": os.cpu_count()}
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")

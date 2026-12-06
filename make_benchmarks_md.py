"""Regenerate docs/BENCHMARKS.md from bench_results/results.jsonl."""
import json
from pathlib import Path

rows = [json.loads(l) for l in Path("bench_results/results.jsonl").read_text().splitlines() if l.strip()]
out = ["# Benchmarks", "",
       "Cubeless money play, duplicate dice (each pair replays the same dice with seats swapped).",
       "ppg = points per game for bot A; ± is the 95% confidence interval. A result is a real",
       "difference only if the interval excludes 0. All runs on a 4-core cloud container.", "",
       "| Date | A | B | ppg (A) | ±95% | A wins | A gammons | B gammons | Games |",
       "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
for r in reversed(rows):
    out.append(f"| {r["date"]} | {r["a"]} | {r["b"]}{" (cube)" if r.get("cube") else ""} | {r['ppg']:+.3f} | {r['ci95']:.3f} | "
               f"{r['a_win_rate']:.1%} | {r['a_gammon_rate']:.1%} | {r['b_gammon_rate']:.1%} | {r['games']} |")
Path("docs/BENCHMARKS.md").write_text("\n".join(out) + "\n")
print("\n".join(out))

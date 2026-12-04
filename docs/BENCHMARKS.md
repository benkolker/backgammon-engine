# Benchmarks

Cubeless money play, duplicate dice (each pair replays the same dice with seats swapped).
ppg = points per game for bot A; ± is the 95% confidence interval. A result is a real
difference only if the interval excludes 0. All runs on a 4-core cloud container.

| Date | A | B | ppg (A) | ±95% | A wins | A gammons | B gammons | Games |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-04 23:55 | net:models/td80_lr0.01/g0010000.npz | heuristic | -0.257 | 0.119 | 44.5% | 10.7% | 19.8% | 600 |
| 2026-12-04 23:54 | net:models/td80_lr0.03/g0010000.npz | heuristic | +0.128 | 0.108 | 53.7% | 15.5% | 12.5% | 600 |
| 2026-12-04 23:54 | net:models/td80_lr0.1/g0010000.npz | heuristic | +0.282 | 0.115 | 60.5% | 18.3% | 13.3% | 600 |
| 2026-12-04 23:40 | gnubg0 | random | +2.692 | 0.024 | 99.9% | 96.3% | 0.0% | 2000 |
| 2026-12-04 23:40 | heuristic | gnubg0 | -0.817 | 0.036 | 21.3% | 5.2% | 25.3% | 4000 |
| 2026-12-04 23:40 | heuristic | random | +2.585 | 0.019 | 99.8% | 94.6% | 0.0% | 4000 |

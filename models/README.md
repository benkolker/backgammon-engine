# Trained nets

| Net | How trained | Benchmarks (vs gnubg 0-ply, ppg, 95% CI) |
| --- | --- | --- |
| `dist_h128/distilled.npz` | 500k positions labelled by gnubg 0-ply, 128 hidden, 30 epochs | cubeless −0.265 ± 0.057; with cube −0.512 ± 0.147. Used in the phone app |
| `dist_h80/distilled.npz` | same data, 80 hidden | not benchmarked |
| `td80_lr0.1/g0010000.npz` | TD(0) self-play, 10k games, lr 0.1, 80 hidden | cubeless −0.578 ± 0.057; with cube −2.465 ± 0.491 |
| `td80_lr0.03/g0010000.npz` | same, lr 0.03 | +0.128 ± 0.108 vs heuristic bot |
| `td80_lr0.01/g0010000.npz` | same, lr 0.01 (stopped) | −0.257 ± 0.119 vs heuristic bot |

All runs used cubeless training targets; cube decisions come from these probabilities via Janowski's formula (`bgbot/cube.py`). Training logs and configs sit beside each net; every benchmark is in `bench_results/results.jsonl` and `docs/BENCHMARKS.md`. Load with `bgbot.net.Net.load(path)` or use `net:<path>` in `python -m bgbot bench`.

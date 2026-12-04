# Experiment log

Newest first. Each entry: weakness, change, evidence, decision.

## E3 — TD learning rate (2026-12-04)

- **Question:** which learning rate for the 80-hidden-unit TD(0) net?
- **Setup:** three runs, same seed, lr 0.1 / 0.03 / 0.01. 10k-game snapshots benchmarked against HeuristicBot, 300 duplicate-dice pairs (600 games) each.
- **Result:** lr 0.1 +0.282 ± 0.115 ppg; lr 0.03 +0.128 ± 0.108; lr 0.01 −0.257 ± 0.119.
- **Decision:** stopped lr 0.01 at 12k games (clearly behind; compute is scarce). Continue 0.1 and 0.03.

## E2 — Duplicate-dice benchmarking (2026-12-04)

- **Change:** each benchmark pair replays the same seeded dice with seats swapped.
- **Effect:** heuristic vs gnubg 0-ply, 4,000 games: ±0.036 ppg (95% CI). Plain independent games typically need several times more games for that precision.
- **Decision:** keep as the standard harness.

## E1 — Move generation correctness (2026-12-04)

- **Check:** our legal-move sets vs gnubg's on 4,500 positions from real games, plus all 21 opening rolls.
- **Result:** identical. Two hand-written test cases initially failed; the expectations were wrong (the opponent's checkers sat on my 1-point, blocking 5/1 and 7/1). The tests were fixed; the engine was unchanged.

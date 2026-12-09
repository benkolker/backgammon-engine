# Roadmap

Stage order (owner's plan): 3 opponents and tournaments, 4 position analyzer, 5 visual
board and dashboard, 6 strength, 7 screen recognition (offline or permitted use only),
8 experiment orchestration.

| Stage | State (2026-12-08) |
|---|---|
| 3 Tournaments | done, except error metrics inside tournaments and style opponents |
| 4 Analyzer | done: dice, score, cube, Position ID, XGID, editor |
| 5 Dashboard | partly: statistics report and hint arrows; no charts or game replay |
| 6 Strength | baseline and one training round done; nothing promoted; paused by the owner |
| 7 Recognition | started: checkers from saved PNGs of generated boards only |
| 8 Orchestration | separate tools exist (distill, gate, baseline.ps1); not automated |

## Remaining
1. Recognition on a real, permitted program: samples, capture, dice and cube.
2. One command that trains, evaluates, promotes on approval and restores on failure.
3. Separate race network, or richer input features, tested against a control.
4. Score- and cube-aware evaluation inside 1/2-ply search.
5. Fit cube efficiency; benchmark post-Crawford.
6. Rollouts with variance reduction and cube.
7. Run the Colab notebook once and fix what breaks.
8. Back up the repository somewhere other than this PC.

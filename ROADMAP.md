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
| 7 Recognition | done for gnubg exports and our own window: checkers, dice, cube, live window reading; untested on any other program |
| 8 Orchestration | tools/pipeline.py trains, tests and promotes with restore; no scheduling |

## Remaining
1. Recognition of a third-party program's screen (needs its screenshots; the profile tools exist).
2. Separate race network, or richer input features, tested against a control.
3. Score- and cube-aware evaluation inside 1/2-ply search.
4. Fit cube efficiency; benchmark post-Crawford.
5. Rollouts with variance reduction and cube.
6. Run the Colab notebook once and fix what breaks.
7. Back up the repository somewhere other than this PC.
